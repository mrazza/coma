//! In-process fake MCP Streamable HTTP server for testing `HttpTransport`.

const std = @import("std");
const common = @import("common");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const http = std.http;
const json_rpc = common.json_rpc;
const IncomingRequest = @FieldType(json_rpc.IncomingMessage, "request");

const FakeHttpServer = @This();

/// Behavior preset controlling how `FakeHttpServer` responds to MCP requests and manages connections.
pub const Mode = enum {
    /// Responds to `initialize`, `tools/list`, and `tools/call` with HTTP `200 OK`
    /// `application/json` bodies (and `200 OK` on `DELETE`).
    json_ok,
    /// Responds to `initialize`, `tools/list`, and `tools/call` with HTTP `200 OK`
    /// `text/event-stream` SSE bodies (including an empty priming event on `initialize`).
    sse_ok,
    /// Like `sse_ok`, except `tools/call` streams a keepalive comment, a `notifications/progress`
    /// notification, and a server-initiated `ping` (`id: "srv-ping"`), then waits for the client's
    /// `ping` response before sending the final tool result.
    sse_with_ping,
    /// Like `json_ok` for POST requests, but responds to `DELETE` requests with HTTP `405 Method Not Allowed`.
    delete_405,
    /// Like `json_ok` for `initialize` and `tools/list`, but responds to `tools/call` with
    /// HTTP `400 Bad Request`, a JSON-RPC `-32602` error body, and a `"bogus-error-session"` header.
    status_400_jsonrpc_err,
    /// Succeeds on `initialize` (like `json_ok`), then responds to `tools/list` with HTTP `404 Not Found`.
    status_404_after_init,
    /// Responds to `initialize` with HTTP `500 Internal Server Error` and a `text/plain` body.
    status_500_plain,
    /// Responds to `initialize` with HTTP `202 Accepted` and an empty body (invalid for a JSON-RPC request).
    status_202_on_request,
    /// Succeeds on `initialize` and `tools/list`, then blocks on `tools/call` until `stop()` or cancellation.
    hang_on_call,
    /// Responds with HTTP/1.1 keep-alive to one request per TCP connection and then
    /// immediately closes the socket server-side (simulating idle keep-alive timeouts).
    close_after_first_response,
    /// Holds two concurrent `tools/call` requests at a barrier so they occupy distinct
    /// pooled sockets, responds keep-alive to both, and closes both sockets server-side.
    barrier_two_calls_then_close,
    /// Accepts a TCP connection and closes it without sending HTTP response headers.
    close_fresh_connection_immediately,
};

allocator: Allocator,
io: Io,
net_server: Io.net.Server,
mode: Mode,
mutex: Io.Mutex = .init,
stopping: bool = false,
accepted_connections: usize = 0,
call_barrier_arrived: usize = 0,
call_barrier_event: Io.Event = .unset,
delete_received: bool = false,
saw_auth_header: bool = false,
saw_custom_header: bool = false,
saw_protocol_version: bool = false,
saw_session_id_on_initialized: bool = false,
saw_session_id_on_list: bool = false,
saw_ping_reply: bool = false,
ping_reply_event: Io.Event = .unset,
conn_group: Io.Group = .init,

pub fn start(allocator: Allocator, io: Io, mode: Mode) !*FakeHttpServer {
    const addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    const net_server = try addr.listen(io, .{ .reuse_address = true });

    const self = try allocator.create(FakeHttpServer);
    self.* = .{
        .allocator = allocator,
        .io = io,
        .net_server = net_server,
        .mode = mode,
    };
    try self.conn_group.concurrent(io, acceptLoop, .{self});
    return self;
}

pub fn urlAlloc(self: *const FakeHttpServer, allocator: Allocator) ![]u8 {
    const port = self.net_server.socket.address.getPort();
    return try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/mcp", .{port});
}

pub fn stop(self: *FakeHttpServer) void {
    self.mutex.lockUncancelable(self.io);
    self.stopping = true;
    self.mutex.unlock(self.io);
    self.ping_reply_event.set(self.io);
    self.call_barrier_event.set(self.io);
    self.net_server.deinit(self.io);
    self.conn_group.cancel(self.io);
    self.allocator.destroy(self);
}

fn acceptLoop(self: *FakeHttpServer) Io.Cancelable!void {
    while (true) {
        const stream = self.net_server.accept(self.io) catch |err| {
            if (err == error.Canceled) return error.Canceled;
            return;
        };
        self.mutex.lockUncancelable(self.io);
        self.accepted_connections += 1;
        self.mutex.unlock(self.io);
        self.conn_group.concurrent(self.io, handleConnection, .{ self, stream }) catch {
            stream.close(self.io);
        };
    }
}

const ParsedHeaders = struct {
    has_accept_json: bool = false,
    has_accept_sse: bool = false,
    session_id: ?[]u8 = null,
    protocol_version: ?[]u8 = null,

    fn deinit(self: ParsedHeaders, allocator: Allocator) void {
        if (self.session_id) |s| allocator.free(s);
        if (self.protocol_version) |p| allocator.free(p);
    }
};

fn inspectHeaders(self: *FakeHttpServer, request: *const http.Server.Request) ParsedHeaders {
    var hdrs: ParsedHeaders = .{};
    var it = request.iterateHeaders();
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "accept")) {
            if (std.mem.indexOf(u8, h.value, "application/json") != null) hdrs.has_accept_json = true;
            if (std.mem.indexOf(u8, h.value, "text/event-stream") != null) hdrs.has_accept_sse = true;
        } else if (std.ascii.eqlIgnoreCase(h.name, "authorization") and std.mem.eql(u8, h.value, "Bearer tok-123")) {
            self.mutex.lockUncancelable(self.io);
            self.saw_auth_header = true;
            self.mutex.unlock(self.io);
        } else if (std.ascii.eqlIgnoreCase(h.name, "x-custom") and std.mem.eql(u8, h.value, "val-42")) {
            self.mutex.lockUncancelable(self.io);
            self.saw_custom_header = true;
            self.mutex.unlock(self.io);
        } else if (std.ascii.eqlIgnoreCase(h.name, "mcp-session-id")) {
            if (hdrs.session_id) |old| self.allocator.free(old);
            hdrs.session_id = self.allocator.dupe(u8, h.value) catch null;
        } else if (std.ascii.eqlIgnoreCase(h.name, "mcp-protocol-version")) {
            if (hdrs.protocol_version) |old| self.allocator.free(old);
            hdrs.protocol_version = self.allocator.dupe(u8, h.value) catch null;
        }
    }
    return hdrs;
}

fn handleConnection(self: *FakeHttpServer, stream: Io.net.Stream) Io.Cancelable!void {
    defer stream.close(self.io);

    var read_buf: [8192]u8 = undefined;
    var write_buf: [8192]u8 = undefined;
    var sr = stream.reader(self.io, &read_buf);
    var sw = stream.writer(self.io, &write_buf);
    var http_server = http.Server.init(&sr.interface, &sw.interface);

    while (true) {
        var request = http_server.receiveHead() catch return;
        const hdrs = self.inspectHeaders(&request);
        defer hdrs.deinit(self.allocator);

        if (request.head.method == .DELETE) {
            self.mutex.lockUncancelable(self.io);
            self.delete_received = true;
            self.mutex.unlock(self.io);
            const status: http.Status = if (self.mode == .delete_405) .method_not_allowed else .ok;
            request.respond("", .{ .status = status }) catch return;
            continue;
        }

        // Enforce FastMCP's strict Accept header check on POST.
        if (!hdrs.has_accept_json or !hdrs.has_accept_sse) {
            request.respond("Not Acceptable", .{ .status = .not_acceptable }) catch return;
            continue;
        }

        var body_transfer: [4096]u8 = undefined;
        const body_reader = request.readerExpectNone(&body_transfer);
        var body_out: Io.Writer.Allocating = .init(self.allocator);
        defer body_out.deinit();
        _ = body_reader.streamRemaining(&body_out.writer) catch return;

        if (self.mode == .close_fresh_connection_immediately) return;

        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), body_out.written(), .{}) catch {
            request.respond("bad json", .{ .status = .bad_request }) catch return;
            continue;
        };
        const msg = json_rpc.parseIncomingMessage(parsed) catch {
            request.respond("bad jsonrpc", .{ .status = .bad_request }) catch return;
            continue;
        };

        switch (msg) {
            .notification => |notif| {
                if (std.mem.eql(u8, notif.method, "notifications/initialized")) {
                    self.mutex.lockUncancelable(self.io);
                    if (hdrs.session_id) |sid| {
                        if (std.mem.eql(u8, sid, "sess-abc-123")) self.saw_session_id_on_initialized = true;
                    }
                    if (hdrs.protocol_version) |pv| {
                        if (std.mem.eql(u8, pv, "2025-06-18")) self.saw_protocol_version = true;
                    }
                    self.mutex.unlock(self.io);
                }
                request.respond("", .{ .status = .accepted, .keep_alive = true }) catch return;
                if (self.mode == .close_after_first_response) return;
            },
            .response => |resp| {
                if (resp.id == .string and std.mem.eql(u8, resp.id.string, "srv-ping")) {
                    self.mutex.lockUncancelable(self.io);
                    self.saw_ping_reply = true;
                    self.mutex.unlock(self.io);
                    self.ping_reply_event.set(self.io);
                }
                request.respond("", .{ .status = .accepted, .keep_alive = true }) catch return;
                if (self.mode == .close_after_first_response) return;
            },
            .request => |req_msg| {
                const keep_going = try self.handleRpcRequest(arena.allocator(), &request, req_msg, hdrs.session_id);
                if (!keep_going or self.mode == .close_after_first_response) return;
            },
        }
    }
}

fn handleRpcRequest(
    self: *FakeHttpServer,
    arena: Allocator,
    request: *http.Server.Request,
    req_msg: IncomingRequest,
    req_session_id: ?[]const u8,
) Io.Cancelable!bool {
    const id_int = req_msg.id.integer;

    if (std.mem.eql(u8, req_msg.method, "initialize")) {
        if (self.mode == .status_500_plain) {
            request.respond("Internal Server Error", .{
                .status = .internal_server_error,
                .extra_headers = &.{.{ .name = "content-type", .value = "text/plain" }},
            }) catch return false;
            return true;
        }
        if (self.mode == .status_202_on_request) {
            request.respond("", .{ .status = .accepted }) catch return false;
            return true;
        }
        const resp_json = std.fmt.allocPrint(
            arena,
            "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"result\":{{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"fake-http\",\"version\":\"1.0\"}}}}}}",
            .{id_int},
        ) catch return false;
        self.respondMcp(arena, request, resp_json, "sess-abc-123", true) catch return false;
        return true;
    }

    if (std.mem.eql(u8, req_msg.method, "tools/list")) {
        self.mutex.lockUncancelable(self.io);
        if (req_session_id) |sid| {
            if (std.mem.eql(u8, sid, "sess-abc-123")) self.saw_session_id_on_list = true;
        }
        self.mutex.unlock(self.io);

        if (self.mode == .status_404_after_init) {
            request.respond("Session expired", .{ .status = .not_found }) catch return false;
            return true;
        }

        const resp_json = std.fmt.allocPrint(
            arena,
            "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"result\":{{\"tools\":[{{\"name\":\"echo\",\"description\":\"Echo\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"msg\":{{\"type\":\"string\"}}}},\"required\":[\"msg\"]}}}}]}}}}",
            .{id_int},
        ) catch return false;
        self.respondMcp(arena, request, resp_json, null, false) catch return false;
        return true;
    }

    if (std.mem.eql(u8, req_msg.method, "tools/call")) {
        if (self.mode == .hang_on_call) {
            self.ping_reply_event.wait(self.io) catch return error.Canceled;
            return false;
        }
        if (self.mode == .status_400_jsonrpc_err) {
            const err_json = std.fmt.allocPrint(
                arena,
                "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"error\":{{\"code\":-32602,\"message\":\"Bad tool args\"}}}}",
                .{id_int},
            ) catch return false;
            respondJson(request, .bad_request, err_json, "bogus-error-session") catch return false;
            return true;
        }

        if (self.mode == .barrier_two_calls_then_close) {
            self.mutex.lockUncancelable(self.io);
            self.call_barrier_arrived += 1;
            const arrived = self.call_barrier_arrived;
            self.mutex.unlock(self.io);
            if (arrived == 2) {
                self.call_barrier_event.set(self.io);
            } else if (arrived < 2) {
                self.call_barrier_event.wait(self.io) catch return error.Canceled;
            }
        }

        const msg_arg = extractMsgArg(req_msg);
        if (self.mode == .sse_with_ping) {
            return try self.respondToolCallWithPing(arena, request, id_int, msg_arg);
        }

        const resp_json = std.fmt.allocPrint(
            arena,
            "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"echo:{s}\"}}]}}}}\n",
            .{ id_int, msg_arg },
        ) catch return false;
        self.respondMcp(arena, request, std.mem.trimEnd(u8, resp_json, "\n"), null, false) catch return false;
        if (self.mode == .barrier_two_calls_then_close) return false;
        return true;
    }

    return true;
}

fn respondToolCallWithPing(
    self: *FakeHttpServer,
    arena: Allocator,
    request: *http.Server.Request,
    id_int: i64,
    msg_arg: []const u8,
) Io.Cancelable!bool {
    var resp_buf: [1024]u8 = undefined;
    var stream_resp = request.respondStreaming(&resp_buf, .{
        .respond_options = .{
            .status = .ok,
            .extra_headers = &.{.{ .name = "content-type", .value = "text/event-stream" }},
        },
    }) catch return false;

    stream_resp.writer.writeAll(
        ": keepalive\n" ++
            "event: message\n" ++
            "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{\"progress\":50}}\n\n" ++
            "event: message\n" ++
            "data: {\"jsonrpc\":\"2.0\",\"id\":\"srv-ping\",\"method\":\"ping\"}\n\n",
    ) catch return false;
    stream_resp.writer.flush() catch return false;
    stream_resp.flush() catch return false;

    self.ping_reply_event.wait(self.io) catch return error.Canceled;

    const final_sse = std.fmt.allocPrint(
        arena,
        "event: message\ndata: {{\"jsonrpc\":\"2.0\",\"id\":{d},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"echo:{s}\"}}]}}}}\n\n",
        .{ id_int, msg_arg },
    ) catch return false;
    stream_resp.writer.writeAll(final_sse) catch return false;
    stream_resp.end() catch return false;
    return true;
}

fn respondMcp(
    self: *const FakeHttpServer,
    arena: Allocator,
    request: *http.Server.Request,
    json_body: []const u8,
    session_id: ?[]const u8,
    with_priming: bool,
) !void {
    if (self.mode == .sse_ok or self.mode == .sse_with_ping) {
        const sse_body = if (with_priming)
            try std.fmt.allocPrint(arena, "id: init-1\ndata:\n\nevent: message\ndata: {s}\n\n", .{json_body})
        else
            try std.fmt.allocPrint(arena, "event: message\ndata: {s}\n\n", .{json_body});
        const ct = if (with_priming) "text/event-stream; charset=utf-8" else "text/event-stream";
        try respondWithHeaders(request, .ok, ct, sse_body, session_id);
    } else {
        try respondJson(request, .ok, json_body, session_id);
    }
}

fn respondJson(request: *http.Server.Request, status: http.Status, body: []const u8, session_id: ?[]const u8) !void {
    try respondWithHeaders(request, status, "application/json", body, session_id);
}

fn respondWithHeaders(
    request: *http.Server.Request,
    status: http.Status,
    content_type: []const u8,
    body: []const u8,
    session_id: ?[]const u8,
) !void {
    var hdrs: [2]http.Header = .{
        .{ .name = "content-type", .value = content_type },
        undefined,
    };
    var len: usize = 1;
    if (session_id) |sid| {
        hdrs[len] = .{ .name = "mcp-session-id", .value = sid };
        len += 1;
    }
    try request.respond(body, .{ .status = status, .keep_alive = true, .extra_headers = hdrs[0..len] });
}

fn extractMsgArg(req_msg: IncomingRequest) []const u8 {
    const p = req_msg.params orelse return "";
    const args = p.object.get("arguments") orelse return "";
    if (args != .object) return "";
    const m = args.object.get("msg") orelse return "";
    return if (m == .string) m.string else "";
}
