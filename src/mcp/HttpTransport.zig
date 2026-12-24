//! MCP Streamable HTTP (`2025-06-18`) client transport over `std.http.Client`.
//!
//! Dispatches each outgoing JSON-RPC message as a concurrent HTTP `POST` fiber so
//! parallel tool calls are not serialized by `Client.send_mutex`, client request
//! timeouts apply accurately, and server-initiated requests delivered mid-SSE stream
//! (such as `ping`) can be replied to without deadlock.

const std = @import("std");
const common = @import("common");
const Transport = @import("Transport.zig");
const Client = @import("Client.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const http = std.http;
const json_rpc = common.json_rpc;
const SseReader = common.SseReader;

const HttpTransport = @This();

pub const Header = struct {
    name: []const u8,
    value: []const u8,
};

pub const Options = struct {
    /// Target MCP Streamable HTTP endpoint URL (`http://` or `https://`).
    url: []const u8,
    /// Optional custom HTTP headers (e.g. `Authorization`) sent on every request.
    headers: []const Header = &.{},
    /// Optional borrowed `std.http.Client` (must outlive this transport).
    /// When `null`, `HttpTransport` creates and owns an internal `std.http.Client`.
    http_client: ?*http.Client = null,
    /// Maximum allowed bytes for a single JSON response body or SSE event payload.
    max_message_bytes: usize = 16 * 1024 * 1024,
    /// Maximum time in milliseconds to wait for best-effort `DELETE` session termination on `close`.
    close_timeout_ms: u64 = 2_000,
};

pub const InitError = error{
    InvalidUrl,
    UnsupportedUrlScheme,
    InvalidHeader,
} || Allocator.Error;

const InboxItem = union(enum) {
    message: []u8,
    err: Transport.Error,
};

const ContentKind = enum {
    json,
    event_stream,
    none,
    other,
};

allocator: Allocator,
io: Io,
transport: Transport,
owned_http_client: ?http.Client,
http_client: *http.Client,
url_owned: []u8,
uri: std.Uri,
auth_header: ?[]u8,
user_agent_header: ?[]u8,
extra_headers: []http.Header,
max_message_bytes: usize,
close_timeout_ms: u64,
state_mutex: Io.Mutex,
session_id: ?[]u8,
protocol_version: ?[]u8,
inbox_mutex: Io.Mutex,
inbox_cond: Io.Condition,
inbox: std.ArrayList(InboxItem),
closed: bool,
fatal_err: ?Transport.Error,
close_mutex: Io.Mutex,
task_group: Io.Group,

const vtable: Transport.VTable = .{
    .send = sendImpl,
    .receive = receiveImpl,
    .close = closeImpl,
    .deinit = deinitImpl,
    .set_protocol_version = setProtocolVersionImpl,
};

/// Initializes a heap-allocated Streamable HTTP transport for the given MCP endpoint.
///
/// Validates `options.url` (`http://` or `https://` with a valid host) and all custom
/// headers up front. All string slices in `options` are deep-copied and need not outlive
/// `init`; only a borrowed `options.http_client` (when non-null) must outlive the transport.
pub fn init(allocator: Allocator, io: Io, options: Options) InitError!*HttpTransport {
    const url_owned = try allocator.dupe(u8, options.url);
    errdefer allocator.free(url_owned);

    const uri = std.Uri.parse(url_owned) catch return error.InvalidUrl;
    if (!std.ascii.eqlIgnoreCase(uri.scheme, "http") and !std.ascii.eqlIgnoreCase(uri.scheme, "https")) {
        return error.UnsupportedUrlScheme;
    }
    var host_buf: [Io.net.HostName.max_len]u8 = undefined;
    _ = Io.net.HostName.fromUri(uri, &host_buf) catch return error.InvalidUrl;

    var auth_header: ?[]u8 = null;
    errdefer if (auth_header) |a| allocator.free(a);

    var user_agent_header: ?[]u8 = null;
    errdefer if (user_agent_header) |ua| allocator.free(ua);

    var extra_list: std.ArrayList(http.Header) = .empty;
    errdefer {
        for (extra_list.items) |h| {
            allocator.free(h.name);
            allocator.free(h.value);
        }
        extra_list.deinit(allocator);
    }

    for (options.headers) |hdr| {
        if (!isValidHeaderName(hdr.name) or !isValidHeaderValue(hdr.value)) {
            return error.InvalidHeader;
        }
        if (isTransportManagedHeader(hdr.name)) {
            continue;
        }
        if (std.ascii.eqlIgnoreCase(hdr.name, "authorization")) {
            const copy = try allocator.dupe(u8, hdr.value);
            if (auth_header) |old| allocator.free(old);
            auth_header = copy;
            continue;
        }
        if (std.ascii.eqlIgnoreCase(hdr.name, "user-agent")) {
            const copy = try allocator.dupe(u8, hdr.value);
            if (user_agent_header) |old| allocator.free(old);
            user_agent_header = copy;
            continue;
        }

        const name_copy = try allocator.dupe(u8, hdr.name);
        errdefer allocator.free(name_copy);
        const value_copy = try allocator.dupe(u8, hdr.value);
        errdefer allocator.free(value_copy);
        try extra_list.append(allocator, .{ .name = name_copy, .value = value_copy });
    }

    const extra_headers = try extra_list.toOwnedSlice(allocator);
    errdefer {
        for (extra_headers) |h| {
            allocator.free(h.name);
            allocator.free(h.value);
        }
        allocator.free(extra_headers);
    }

    const self = try allocator.create(HttpTransport);
    self.* = .{
        .allocator = allocator,
        .io = io,
        .transport = .{ .vtable = &vtable },
        .owned_http_client = if (options.http_client == null) .{ .allocator = allocator, .io = io } else null,
        .http_client = undefined,
        .url_owned = url_owned,
        .uri = uri,
        .auth_header = auth_header,
        .user_agent_header = user_agent_header,
        .extra_headers = extra_headers,
        .max_message_bytes = options.max_message_bytes,
        .close_timeout_ms = options.close_timeout_ms,
        .state_mutex = .init,
        .session_id = null,
        .protocol_version = null,
        .inbox_mutex = .init,
        .inbox_cond = .init,
        .inbox = .empty,
        .closed = false,
        .fatal_err = null,
        .close_mutex = .init,
        .task_group = .init,
    };
    self.http_client = if (options.http_client) |borrowed| borrowed else &self.owned_http_client.?;
    return self;
}

/// Returns the `Transport` interface pointer for this `HttpTransport`.
pub fn asTransport(self: *HttpTransport) *Transport {
    return &self.transport;
}

/// Serializes `payload` and spawns a concurrent HTTP POST fiber onto `self.task_group`.
pub fn send(self: *HttpTransport, io: Io, payload: Transport.JsonPayload) Transport.Error!void {
    const body = try common.json.stringifyAlloc(self.allocator, payload, .{});
    errdefer self.allocator.free(body);

    self.inbox_mutex.lockUncancelable(io);
    defer self.inbox_mutex.unlock(io);

    if (self.closed) return error.TransportClosed;
    if (self.fatal_err) |e| return e;

    self.task_group.concurrent(io, executePost, .{ self, body, payload.expects_response }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SendFailed,
    };
}

/// Waits for and parses the next incoming JSON-RPC 2.0 message into `arena`.
pub fn receive(self: *HttpTransport, arena: Allocator) Transport.Error!json_rpc.IncomingMessage {
    const io = self.io;

    const item: InboxItem = blk: {
        try self.inbox_mutex.lock(io);
        defer self.inbox_mutex.unlock(io);

        while (self.inbox.items.len == 0) {
            if (self.closed) return error.TransportClosed;
            if (self.fatal_err) |e| return e;
            try self.inbox_cond.wait(io, &self.inbox_mutex);
        }

        break :blk self.inbox.orderedRemove(0);
    };

    switch (item) {
        .err => |e| return e,
        .message => |raw_json| {
            defer self.allocator.free(raw_json);

            const json_val = std.json.parseFromSliceLeaky(
                std.json.Value,
                arena,
                raw_json,
                .{ .allocate = .alloc_always },
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidMessage,
            };

            return json_rpc.parseIncomingMessage(json_val) catch return error.InvalidMessage;
        },
    }
}

/// Stores the negotiated MCP protocol version so subsequent requests include `MCP-Protocol-Version`.
pub fn setProtocolVersion(self: *HttpTransport, io: Io, version: []const u8) Allocator.Error!void {
    if (!isValidHeaderValue(version)) return;
    const copy = try self.allocator.dupe(u8, version);
    self.state_mutex.lockUncancelable(io);
    defer self.state_mutex.unlock(io);
    if (self.protocol_version) |old| self.allocator.free(old);
    self.protocol_version = copy;
}

/// Idempotently closes the transport, cancels and joins all in-flight HTTP POST fibers,
/// and sends a best-effort HTTP `DELETE` when an `Mcp-Session-Id` is active.
pub fn close(self: *HttpTransport, io: Io) void {
    const old_cancel_protect = io.swapCancelProtection(.blocked);
    defer _ = io.swapCancelProtection(old_cancel_protect);

    self.close_mutex.lockUncancelable(io);
    defer self.close_mutex.unlock(io);

    {
        self.inbox_mutex.lockUncancelable(io);
        defer self.inbox_mutex.unlock(io);
        if (self.closed) return;
        self.closed = true;
        self.inbox_cond.broadcast(io);
    }

    // Cancel and join every in-flight POST fiber so all active HTTP requests release
    // their pooled connections cleanly before we issue DELETE or deinit `http_client`.
    self.task_group.cancel(io);

    const sid_copy, const proto_copy = self.snapshotSessionState(io);
    defer if (sid_copy) |s| self.allocator.free(s);
    defer if (proto_copy) |p| self.allocator.free(p);

    if (sid_copy) |sid| {
        if (self.close_timeout_ms > 0) {
            var done_event: Io.Event = .unset;
            if (io.concurrent(sendDeleteSession, .{ self, sid, proto_copy, &done_event })) |fut_val| {
                var del_fut = fut_val;
                const timeout: Io.Timeout = .{
                    .duration = .{
                        .raw = .fromMilliseconds(@intCast(self.close_timeout_ms)),
                        .clock = .awake,
                    },
                };
                done_event.waitTimeout(io, timeout) catch {
                    del_fut.cancel(io);
                    return;
                };
                del_fut.await(io);
            } else |_| {}
        }
    }
}

/// Closes the transport (if still open) and frees all owned resources.
pub fn deinit(self: *HttpTransport, io: Io) void {
    self.close(io);

    for (self.inbox.items) |item| {
        switch (item) {
            .message => |m| self.allocator.free(m),
            .err => {},
        }
    }
    self.inbox.deinit(self.allocator);

    if (self.session_id) |s| self.allocator.free(s);
    if (self.protocol_version) |p| self.allocator.free(p);
    if (self.auth_header) |a| self.allocator.free(a);
    if (self.user_agent_header) |ua| self.allocator.free(ua);
    for (self.extra_headers) |h| {
        self.allocator.free(h.name);
        self.allocator.free(h.value);
    }
    self.allocator.free(self.extra_headers);
    self.allocator.free(self.url_owned);

    if (self.owned_http_client) |*owned| {
        owned.deinit();
    }

    self.allocator.destroy(self);
}

fn sendImpl(t: *Transport, io: Io, payload: Transport.JsonPayload) Transport.Error!void {
    const self: *HttpTransport = @alignCast(@fieldParentPtr("transport", t));
    return self.send(io, payload);
}

fn receiveImpl(t: *Transport, arena: Allocator) Transport.Error!json_rpc.IncomingMessage {
    const self: *HttpTransport = @alignCast(@fieldParentPtr("transport", t));
    return self.receive(arena);
}

fn closeImpl(t: *Transport, io: Io) void {
    const self: *HttpTransport = @alignCast(@fieldParentPtr("transport", t));
    self.close(io);
}

fn deinitImpl(t: *Transport, io: Io) void {
    const self: *HttpTransport = @alignCast(@fieldParentPtr("transport", t));
    self.deinit(io);
}

fn setProtocolVersionImpl(t: *Transport, io: Io, version: []const u8) Allocator.Error!void {
    const self: *HttpTransport = @alignCast(@fieldParentPtr("transport", t));
    return self.setProtocolVersion(io, version);
}

fn snapshotSessionState(self: *HttpTransport, io: Io) struct { ?[]u8, ?[]u8 } {
    self.state_mutex.lockUncancelable(io);
    defer self.state_mutex.unlock(io);

    const sid = if (self.session_id) |s| self.allocator.dupe(u8, s) catch null else null;
    const proto = if (self.protocol_version) |p| self.allocator.dupe(u8, p) catch null else null;
    return .{ sid, proto };
}

fn updateSessionId(self: *HttpTransport, io: Io, new_id: []const u8) Allocator.Error!void {
    if (!isValidSessionId(new_id)) return;
    const copy = try self.allocator.dupe(u8, new_id);
    self.state_mutex.lockUncancelable(io);
    defer self.state_mutex.unlock(io);
    if (self.session_id) |old| self.allocator.free(old);
    self.session_id = copy;
}

fn clearSessionId(self: *HttpTransport, io: Io) void {
    self.state_mutex.lockUncancelable(io);
    defer self.state_mutex.unlock(io);
    if (self.session_id) |old| {
        self.allocator.free(old);
        self.session_id = null;
    }
}

fn isClosed(self: *HttpTransport) bool {
    self.inbox_mutex.lockUncancelable(self.io);
    defer self.inbox_mutex.unlock(self.io);
    return self.closed;
}

fn isClosedOrFailed(self: *HttpTransport) bool {
    self.inbox_mutex.lockUncancelable(self.io);
    defer self.inbox_mutex.unlock(self.io);
    return self.closed or self.fatal_err != null;
}

fn pushMessage(self: *HttpTransport, raw_json: []u8) bool {
    self.inbox_mutex.lockUncancelable(self.io);
    defer self.inbox_mutex.unlock(self.io);

    if (self.closed) {
        self.allocator.free(raw_json);
        return false;
    }

    self.inbox.append(self.allocator, .{ .message = raw_json }) catch {
        self.allocator.free(raw_json);
        if (self.fatal_err == null) self.fatal_err = error.OutOfMemory;
        self.inbox_cond.broadcast(self.io);
        return false;
    };
    self.inbox_cond.signal(self.io);
    return true;
}

fn failTransport(self: *HttpTransport, err: Transport.Error) void {
    self.inbox_mutex.lockUncancelable(self.io);
    defer self.inbox_mutex.unlock(self.io);

    if (self.closed) return;
    if (self.fatal_err == null) {
        self.fatal_err = err;
    }
    self.inbox_cond.broadcast(self.io);
}

fn buildRequestHeaders(
    self: *const HttpTransport,
    allocator: Allocator,
    include_accept: bool,
    session_id: ?[]const u8,
    protocol_version: ?[]const u8,
) Allocator.Error![]http.Header {
    var list: std.ArrayList(http.Header) = .empty;
    errdefer list.deinit(allocator);

    try list.ensureTotalCapacity(allocator, self.extra_headers.len + 3);
    if (include_accept) {
        list.appendAssumeCapacity(.{ .name = "Accept", .value = "application/json, text/event-stream" });
    }
    if (session_id) |sid| {
        list.appendAssumeCapacity(.{ .name = "Mcp-Session-Id", .value = sid });
    }
    if (protocol_version) |pv| {
        list.appendAssumeCapacity(.{ .name = "MCP-Protocol-Version", .value = pv });
    }
    for (self.extra_headers) |h| {
        list.appendAssumeCapacity(h);
    }
    return try list.toOwnedSlice(allocator);
}

fn buildStdHeaders(self: *const HttpTransport, content_type: http.Client.Request.Headers.Value) http.Client.Request.Headers {
    return .{
        .content_type = content_type,
        .accept_encoding = .{ .override = "identity" },
        .authorization = if (self.auth_header) |a| .{ .override = a } else .default,
        .user_agent = if (self.user_agent_header) |ua| .{ .override = ua } else .default,
    };
}

fn executePost(self: *HttpTransport, body: []u8, expects_response: bool) Io.Cancelable!void {
    defer self.allocator.free(body);

    const io = self.io;
    const sid_copy, const proto_copy = self.snapshotSessionState(io);
    defer if (sid_copy) |s| self.allocator.free(s);
    defer if (proto_copy) |p| self.allocator.free(p);

    const req_headers = self.buildRequestHeaders(self.allocator, true, sid_copy, proto_copy) catch {
        self.failTransport(error.OutOfMemory);
        return;
    };
    defer self.allocator.free(req_headers);

    var req = self.http_client.request(.POST, self.uri, .{
        .redirect_behavior = .not_allowed,
        .headers = self.buildStdHeaders(.{ .override = "application/json" }),
        .extra_headers = req_headers,
    }) catch |err| {
        if (err == error.Canceled) return error.Canceled;
        if (err == error.OutOfMemory) {
            self.failTransport(error.OutOfMemory);
            return;
        }
        if (!self.isClosed()) {
            std.log.warn("MCP HTTP POST connect failed ({s}): {s}", .{ self.url_owned, @errorName(err) });
            self.failTransport(error.SendFailed);
        }
        return;
    };
    var keep_conn = false;
    defer {
        if (!keep_conn) {
            if (req.connection) |conn| conn.closing = true;
        }
        req.deinit();
    }

    req.sendBodyComplete(body) catch |err| {
        try io.checkCancel();
        if (self.isClosed()) return;
        std.log.warn("MCP HTTP POST send failed ({s}): {s}", .{ self.url_owned, @errorName(err) });
        self.failTransport(error.SendFailed);
        return;
    };

    var response = req.receiveHead(&.{}) catch |err| {
        if (err == error.Canceled) return error.Canceled;
        try io.checkCancel();
        if (self.isClosed()) return;
        std.log.warn("MCP HTTP POST receiveHead failed ({s}): {s}", .{ self.url_owned, @errorName(err) });
        self.failTransport(error.ReceiveFailed);
        return;
    };

    // Extract all header metadata BEFORE calling `response.reader()` (which invalidates `response.head` strings).
    const status = response.head.status;
    const content_kind = classifyContentType(response.head.content_type);

    if (status.class() == .success) {
        var header_it = response.head.iterateHeaders();
        while (header_it.next()) |h| {
            if (std.ascii.eqlIgnoreCase(h.name, "mcp-session-id")) {
                self.updateSessionId(io, h.value) catch {
                    self.failTransport(error.OutOfMemory);
                    return;
                };
            }
        }
    }

    if (status == .accepted or status == .no_content) {
        keep_conn = true;
        if (expects_response) {
            std.log.warn("MCP HTTP server returned {d} for a JSON-RPC request ({s})", .{ @backingInt(status), self.url_owned });
            self.failTransport(error.ReceiveFailed);
        }
        return;
    }

    if (status == .not_found and sid_copy != null) {
        self.clearSessionId(io);
        if (!self.isClosed()) {
            std.log.warn("MCP HTTP session expired or not found (404) at {s}", .{self.url_owned});
            self.failTransport(error.TransportClosed);
        }
        return;
    }

    if (status.class() != .success) {
        if (content_kind == .json) json_err: {
            var transfer_buf: [4096]u8 = undefined;
            const reader = response.reader(&transfer_buf);
            const raw_body = self.readBoundedBody(reader) catch |err| {
                try io.checkCancel();
                if (self.isClosed()) return;
                if (err == error.OutOfMemory) {
                    self.failTransport(error.OutOfMemory);
                    return;
                }
                break :json_err;
            };
            keep_conn = true;
            const trimmed = std.mem.trim(u8, raw_body, " \t\r\n");
            if (trimmed.len > 0) {
                const is_rpc_err = self.isValidJsonRpcErrorBody(trimmed) catch {
                    self.allocator.free(raw_body);
                    self.failTransport(error.OutOfMemory);
                    return;
                };
                if (is_rpc_err) {
                    _ = self.pushMessage(raw_body);
                    return;
                }
            }
            self.allocator.free(raw_body);
        }
        if (!self.isClosed()) {
            std.log.warn("MCP HTTP server returned status {d} ({s})", .{ @backingInt(status), self.url_owned });
            self.failTransport(error.ReceiveFailed);
        }
        return;
    }

    var transfer_buf: [4096]u8 = undefined;
    const body_reader = response.reader(&transfer_buf);

    switch (content_kind) {
        .json => {
            const raw_body = self.readBoundedBody(body_reader) catch |err| {
                try io.checkCancel();
                if (self.isClosed()) return;
                if (err == error.OutOfMemory) {
                    self.failTransport(error.OutOfMemory);
                    return;
                }
                std.log.warn("MCP HTTP failed reading JSON response ({s}): {s}", .{ self.url_owned, @errorName(err) });
                self.failTransport(error.ReceiveFailed);
                return;
            };
            keep_conn = true;

            const delivered = self.enqueueJsonPayload(raw_body);
            if (expects_response and delivered == 0 and !self.isClosedOrFailed()) {
                self.failTransport(error.ReceiveFailed);
            }
        },
        .event_stream => {
            var sse = SseReader.initWithOptions(self.allocator, body_reader, .{
                .max_event_bytes = self.max_message_bytes,
            });
            defer sse.deinit();

            var delivered: usize = 0;
            while (true) {
                const maybe_ev = sse.nextEvent() catch |err| {
                    try io.checkCancel();
                    if (self.isClosed()) return;
                    if (err == error.OutOfMemory) {
                        self.failTransport(error.OutOfMemory);
                        return;
                    }
                    std.log.warn("MCP HTTP SSE stream error ({s}): {s}", .{ self.url_owned, @errorName(err) });
                    self.failTransport(error.ReceiveFailed);
                    return;
                };
                const ev = maybe_ev orelse break;

                if (!std.mem.eql(u8, ev.event_type, "message")) continue;

                const data_copy = self.allocator.dupe(u8, ev.data) catch {
                    self.failTransport(error.OutOfMemory);
                    return;
                };
                delivered += self.enqueueJsonPayload(data_copy);
            }
            keep_conn = true;

            if (expects_response and delivered == 0 and !self.isClosedOrFailed()) {
                std.log.warn("MCP HTTP SSE stream ended without a response ({s})", .{self.url_owned});
                self.failTransport(error.ReceiveFailed);
            }
        },
        .none => {
            if (expects_response) {
                std.log.warn("MCP HTTP 200 response missing Content-Type ({s})", .{self.url_owned});
                self.failTransport(error.ReceiveFailed);
            }
        },
        .other => {
            if (expects_response) {
                std.log.warn("MCP HTTP 200 response had unsupported Content-Type ({s})", .{self.url_owned});
                self.failTransport(error.ReceiveFailed);
            }
        },
    }
}

/// Takes ownership of `raw_body`, enqueuing either a single JSON-RPC message or each
/// item of a JSON-RPC batch array (for MCP `2025-03-26` compatibility).
/// Returns the number of enqueued messages.
fn enqueueJsonPayload(self: *HttpTransport, raw_body: []u8) usize {
    const trimmed = std.mem.trim(u8, raw_body, " \t\r\n");
    if (trimmed.len == 0) {
        self.allocator.free(raw_body);
        return 0;
    }

    if (trimmed[0] == '[') {
        defer self.allocator.free(raw_body);
        var temp_arena = std.heap.ArenaAllocator.init(self.allocator);
        defer temp_arena.deinit();

        const parsed = std.json.parseFromSliceLeaky(std.json.Value, temp_arena.allocator(), trimmed, .{}) catch |err| {
            if (err == error.OutOfMemory) {
                self.failTransport(error.OutOfMemory);
                return 0;
            }
            // Let `receive()` classify malformed JSON as `error.InvalidMessage`.
            const fallback = self.allocator.dupe(u8, trimmed) catch {
                self.failTransport(error.OutOfMemory);
                return 0;
            };
            return if (self.pushMessage(fallback)) 1 else 0;
        };

        if (parsed != .array) {
            const fallback = self.allocator.dupe(u8, trimmed) catch {
                self.failTransport(error.OutOfMemory);
                return 0;
            };
            return if (self.pushMessage(fallback)) 1 else 0;
        }

        var count: usize = 0;
        for (parsed.array.items) |elem| {
            const elem_json = common.json.stringifyAlloc(self.allocator, elem, .{}) catch {
                self.failTransport(error.OutOfMemory);
                return count;
            };
            if (!self.pushMessage(elem_json)) return count;
            count += 1;
        }
        return count;
    }

    return if (self.pushMessage(raw_body)) 1 else 0;
}

fn isValidJsonRpcErrorBody(self: *const HttpTransport, body: []const u8) Allocator.Error!bool {
    var temp_arena = std.heap.ArenaAllocator.init(self.allocator);
    defer temp_arena.deinit();

    const parsed = std.json.parseFromSliceLeaky(std.json.Value, temp_arena.allocator(), body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    const msg = json_rpc.parseIncomingMessage(parsed) catch return false;
    return switch (msg) {
        .response => |resp| resp.payload == .@"error",
        else => false,
    };
}

fn readBoundedBody(self: *const HttpTransport, reader: *Io.Reader) (Allocator.Error || error{ ReadFailed, MessageTooLarge })![]u8 {
    var out: Io.Writer.Allocating = .init(self.allocator);
    errdefer out.deinit();

    while (true) {
        const remaining = (self.max_message_bytes +| 1) -| out.written().len;
        if (remaining == 0) return error.MessageTooLarge;
        _ = reader.stream(&out.writer, .limited(remaining)) catch |err| switch (err) {
            error.EndOfStream => break,
            error.WriteFailed => return error.OutOfMemory,
            error.ReadFailed => return error.ReadFailed,
        };
        if (out.written().len > self.max_message_bytes) return error.MessageTooLarge;
    }

    return try out.toOwnedSlice();
}

fn sendDeleteSession(self: *HttpTransport, session_id: []const u8, protocol_version: ?[]const u8, done_event: *Io.Event) void {
    // Allow `close()`'s timeout to cancel a hung DELETE request.
    _ = self.io.swapCancelProtection(.unblocked);
    defer done_event.set(self.io);

    const req_headers = self.buildRequestHeaders(self.allocator, false, session_id, protocol_version) catch return;
    defer self.allocator.free(req_headers);

    var req = self.http_client.request(.DELETE, self.uri, .{
        .redirect_behavior = .not_allowed,
        .headers = self.buildStdHeaders(.omit),
        .extra_headers = req_headers,
    }) catch return;
    defer {
        // Close teardown connections rather than draining potentially large/slow DELETE or 405 bodies.
        if (req.connection) |conn| conn.closing = true;
        req.deinit();
    }

    req.sendBodiless() catch return;
    _ = req.receiveHead(&.{}) catch return;
}

fn classifyContentType(maybe_ct: ?[]const u8) ContentKind {
    const raw = maybe_ct orelse return .none;
    const semi = std.mem.indexOfScalar(u8, raw, ';') orelse raw.len;
    const media_type = std.mem.trim(u8, raw[0..semi], " \t");
    if (media_type.len == 0) return .none;
    if (std.ascii.eqlIgnoreCase(media_type, "application/json")) return .json;
    if (std.ascii.eqlIgnoreCase(media_type, "text/event-stream")) return .event_stream;
    return .other;
}

fn isValidHeaderName(name: []const u8) bool {
    if (name.len == 0) return false;
    for (name) |c| {
        // RFC 7230 token characters (tchar).
        const ok = std.ascii.isAlphanumeric(c) or switch (c) {
            '!', '#', '$', '%', '&', '\'', '*', '+', '-', '.', '^', '_', '`', '|', '~' => true,
            else => false,
        };
        if (!ok) return false;
    }
    return true;
}

fn isValidHeaderValue(value: []const u8) bool {
    for (value) |c| {
        if (c == '\r' or c == '\n' or c == 0) return false;
    }
    return true;
}

fn isValidSessionId(id: []const u8) bool {
    if (id.len == 0) return false;
    for (id) |c| {
        // MCP Streamable HTTP spec: visible ASCII characters (0x21..=0x7E).
        if (c < 0x21 or c > 0x7E) return false;
    }
    return true;
}

fn isTransportManagedHeader(name: []const u8) bool {
    const managed = [_][]const u8{
        "content-type",
        "accept",
        "mcp-session-id",
        "mcp-protocol-version",
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "accept-encoding",
    };
    for (managed) |m| {
        if (std.ascii.eqlIgnoreCase(name, m)) return true;
    }
    return false;
}

// --- Tests ---

const MockHttpMcpServer = struct {
    const Mode = enum {
        json_ok,
        sse_ok,
        sse_with_ping,
        delete_405,
        status_400_jsonrpc_err,
        status_404_after_init,
        status_500_plain,
        status_202_on_request,
        hang_on_call,
    };

    allocator: Allocator,
    io: Io,
    net_server: Io.net.Server,
    mode: Mode,
    mutex: Io.Mutex = .init,
    stopping: bool = false,
    delete_received: bool = false,
    saw_auth_header: bool = false,
    saw_custom_header: bool = false,
    saw_protocol_version: bool = false,
    saw_session_id_on_initialized: bool = false,
    saw_session_id_on_list: bool = false,
    saw_ping_reply: bool = false,
    ping_reply_event: Io.Event = .unset,
    conn_group: Io.Group = .init,

    fn start(allocator: Allocator, io: Io, mode: Mode) !*MockHttpMcpServer {
        const addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
        const net_server = try addr.listen(io, .{ .reuse_address = true });

        const self = try allocator.create(MockHttpMcpServer);
        self.* = .{
            .allocator = allocator,
            .io = io,
            .net_server = net_server,
            .mode = mode,
        };
        try self.conn_group.concurrent(io, acceptLoop, .{self});
        return self;
    }

    fn urlAlloc(self: *const MockHttpMcpServer, allocator: Allocator) ![]u8 {
        const port = self.net_server.socket.address.getPort();
        return try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/mcp", .{port});
    }

    fn stop(self: *MockHttpMcpServer) void {
        self.mutex.lockUncancelable(self.io);
        self.stopping = true;
        self.mutex.unlock(self.io);
        self.ping_reply_event.set(self.io);
        self.net_server.deinit(self.io);
        self.conn_group.cancel(self.io);
        self.allocator.destroy(self);
    }

    fn acceptLoop(self: *MockHttpMcpServer) Io.Cancelable!void {
        while (true) {
            const stream = self.net_server.accept(self.io) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                return;
            };
            self.conn_group.concurrent(self.io, handleConnection, .{ self, stream }) catch {
                stream.close(self.io);
            };
        }
    }

    fn handleConnection(self: *MockHttpMcpServer, stream: Io.net.Stream) Io.Cancelable!void {
        defer stream.close(self.io);

        var read_buf: [8192]u8 = undefined;
        var write_buf: [8192]u8 = undefined;
        var sr = stream.reader(self.io, &read_buf);
        var sw = stream.writer(self.io, &write_buf);
        var http_server = http.Server.init(&sr.interface, &sw.interface);

        while (true) {
            var request = http_server.receiveHead() catch return;

            var has_accept_json = false;
            var has_accept_sse = false;
            var req_session_id: ?[]u8 = null;
            defer if (req_session_id) |s| self.allocator.free(s);
            var req_proto: ?[]u8 = null;
            defer if (req_proto) |p| self.allocator.free(p);

            var it = request.iterateHeaders();
            while (it.next()) |h| {
                if (std.ascii.eqlIgnoreCase(h.name, "accept")) {
                    if (std.mem.indexOf(u8, h.value, "application/json") != null) has_accept_json = true;
                    if (std.mem.indexOf(u8, h.value, "text/event-stream") != null) has_accept_sse = true;
                } else if (std.ascii.eqlIgnoreCase(h.name, "authorization") and std.mem.eql(u8, h.value, "Bearer tok-123")) {
                    self.mutex.lockUncancelable(self.io);
                    self.saw_auth_header = true;
                    self.mutex.unlock(self.io);
                } else if (std.ascii.eqlIgnoreCase(h.name, "x-custom") and std.mem.eql(u8, h.value, "val-42")) {
                    self.mutex.lockUncancelable(self.io);
                    self.saw_custom_header = true;
                    self.mutex.unlock(self.io);
                } else if (std.ascii.eqlIgnoreCase(h.name, "mcp-session-id")) {
                    req_session_id = self.allocator.dupe(u8, h.value) catch null;
                } else if (std.ascii.eqlIgnoreCase(h.name, "mcp-protocol-version")) {
                    req_proto = self.allocator.dupe(u8, h.value) catch null;
                }
            }

            if (request.head.method == .DELETE) {
                self.mutex.lockUncancelable(self.io);
                self.delete_received = true;
                self.mutex.unlock(self.io);
                const status: http.Status = if (self.mode == .delete_405) .method_not_allowed else .ok;
                request.respond("", .{ .status = status }) catch return;
                continue;
            }

            // Enforce FastMCP's strict Accept header check on POST.
            if (!has_accept_json or !has_accept_sse) {
                request.respond("Not Acceptable", .{ .status = .not_acceptable }) catch return;
                continue;
            }

            var body_transfer: [4096]u8 = undefined;
            const body_reader = request.readerExpectNone(&body_transfer);
            var body_out: Io.Writer.Allocating = .init(self.allocator);
            defer body_out.deinit();
            _ = body_reader.streamRemaining(&body_out.writer) catch return;
            const body_str = body_out.written();

            var arena = std.heap.ArenaAllocator.init(self.allocator);
            defer arena.deinit();
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), body_str, .{}) catch {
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
                        if (req_session_id) |sid| {
                            if (std.mem.eql(u8, sid, "sess-abc-123")) self.saw_session_id_on_initialized = true;
                        }
                        if (req_proto) |pv| {
                            if (std.mem.eql(u8, pv, "2025-06-18")) self.saw_protocol_version = true;
                        }
                        self.mutex.unlock(self.io);
                    }
                    request.respond("", .{ .status = .accepted }) catch return;
                },
                .response => |resp| {
                    if (resp.id == .string and std.mem.eql(u8, resp.id.string, "srv-ping")) {
                        self.mutex.lockUncancelable(self.io);
                        self.saw_ping_reply = true;
                        self.mutex.unlock(self.io);
                        self.ping_reply_event.set(self.io);
                    }
                    request.respond("", .{ .status = .accepted }) catch return;
                },
                .request => |req_msg| {
                    const id_int = req_msg.id.integer;
                    if (std.mem.eql(u8, req_msg.method, "initialize")) {
                        if (self.mode == .status_500_plain) {
                            request.respond("Internal Server Error", .{
                                .status = .internal_server_error,
                                .extra_headers = &.{.{ .name = "content-type", .value = "text/plain" }},
                            }) catch return;
                            continue;
                        }
                        if (self.mode == .status_202_on_request) {
                            request.respond("", .{ .status = .accepted }) catch return;
                            continue;
                        }
                        const resp_json = std.fmt.allocPrint(
                            arena.allocator(),
                            "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"result\":{{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"mock-http\",\"version\":\"1.0\"}}}}}}",
                            .{id_int},
                        ) catch return;

                        if (self.mode == .sse_ok or self.mode == .sse_with_ping) {
                            const sse_body = std.fmt.allocPrint(
                                arena.allocator(),
                                "id: init-1\ndata:\n\nevent: message\ndata: {s}\n\n",
                                .{resp_json},
                            ) catch return;
                            request.respond(sse_body, .{
                                .status = .ok,
                                .extra_headers = &.{
                                    .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
                                    .{ .name = "mcp-session-id", .value = "sess-abc-123" },
                                },
                            }) catch return;
                        } else {
                            request.respond(resp_json, .{
                                .status = .ok,
                                .extra_headers = &.{
                                    .{ .name = "content-type", .value = "application/json" },
                                    .{ .name = "mcp-session-id", .value = "sess-abc-123" },
                                },
                            }) catch return;
                        }
                    } else if (std.mem.eql(u8, req_msg.method, "tools/list")) {
                        self.mutex.lockUncancelable(self.io);
                        if (req_session_id) |sid| {
                            if (std.mem.eql(u8, sid, "sess-abc-123")) self.saw_session_id_on_list = true;
                        }
                        self.mutex.unlock(self.io);

                        if (self.mode == .status_404_after_init) {
                            request.respond("Session expired", .{ .status = .not_found }) catch return;
                            continue;
                        }

                        const resp_json = std.fmt.allocPrint(
                            arena.allocator(),
                            "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"result\":{{\"tools\":[{{\"name\":\"echo\",\"description\":\"Echo\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"msg\":{{\"type\":\"string\"}}}},\"required\":[\"msg\"]}}}}]}}}}",
                            .{id_int},
                        ) catch return;

                        if (self.mode == .sse_ok or self.mode == .sse_with_ping) {
                            const sse_body = std.fmt.allocPrint(arena.allocator(), "event: message\ndata: {s}\n\n", .{resp_json}) catch return;
                            request.respond(sse_body, .{
                                .status = .ok,
                                .extra_headers = &.{.{ .name = "content-type", .value = "text/event-stream" }},
                            }) catch return;
                        } else {
                            request.respond(resp_json, .{
                                .status = .ok,
                                .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }},
                            }) catch return;
                        }
                    } else if (std.mem.eql(u8, req_msg.method, "tools/call")) {
                        if (self.mode == .hang_on_call) {
                            // Block until server stops so we can verify `close()` cancels hung requests.
                            self.ping_reply_event.wait(self.io) catch return error.Canceled;
                            return;
                        }
                        if (self.mode == .status_400_jsonrpc_err) {
                            const err_json = std.fmt.allocPrint(
                                arena.allocator(),
                                "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"error\":{{\"code\":-32602,\"message\":\"Bad tool args\"}}}}",
                                .{id_int},
                            ) catch return;
                            request.respond(err_json, .{
                                .status = .bad_request,
                                .extra_headers = &.{
                                    .{ .name = "content-type", .value = "application/json" },
                                    .{ .name = "mcp-session-id", .value = "bogus-error-session" },
                                },
                            }) catch return;
                            continue;
                        }

                        const msg_arg: []const u8 = blk: {
                            const p = req_msg.params orelse break :blk "";
                            const args = p.object.get("arguments") orelse break :blk "";
                            if (args != .object) break :blk "";
                            const m = args.object.get("msg") orelse break :blk "";
                            break :blk if (m == .string) m.string else "";
                        };

                        if (self.mode == .sse_with_ping) {
                            var resp_buf: [1024]u8 = undefined;
                            var stream_resp = request.respondStreaming(&resp_buf, .{
                                .respond_options = .{
                                    .status = .ok,
                                    .extra_headers = &.{.{ .name = "content-type", .value = "text/event-stream" }},
                                },
                            }) catch return;

                            // First send a server-initiated ping over the SSE stream and flush.
                            stream_resp.writer.writeAll(
                                ": keepalive\n" ++
                                    "event: message\n" ++
                                    "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{\"progress\":50}}\n\n" ++
                                    "event: message\n" ++
                                    "data: {\"jsonrpc\":\"2.0\",\"id\":\"srv-ping\",\"method\":\"ping\"}\n\n",
                            ) catch return;
                            stream_resp.writer.flush() catch return;
                            stream_resp.flush() catch return;

                            // Wait for client's concurrent POST reply to the ping before finishing the tool call!
                            self.ping_reply_event.wait(self.io) catch return error.Canceled;

                            const final_json = std.fmt.allocPrint(
                                arena.allocator(),
                                "event: message\ndata: {{\"jsonrpc\":\"2.0\",\"id\":{d},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"echo:{s}\"}}]}}}}\n\n",
                                .{ id_int, msg_arg },
                            ) catch return;
                            stream_resp.writer.writeAll(final_json) catch return;
                            stream_resp.end() catch return;
                        } else if (self.mode == .sse_ok) {
                            const sse_body = std.fmt.allocPrint(
                                arena.allocator(),
                                "event: message\ndata: {{\"jsonrpc\":\"2.0\",\"id\":{d},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"echo:{s}\"}}]}}}}\n\n",
                                .{ id_int, msg_arg },
                            ) catch return;
                            request.respond(sse_body, .{
                                .status = .ok,
                                .extra_headers = &.{.{ .name = "content-type", .value = "text/event-stream" }},
                            }) catch return;
                        } else {
                            const resp_json = std.fmt.allocPrint(
                                arena.allocator(),
                                "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"echo:{s}\"}}]}}}}\n",
                                .{ id_int, msg_arg },
                            ) catch return;
                            request.respond(resp_json, .{
                                .status = .ok,
                                .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }},
                            }) catch return;
                        }
                    }
                },
            }
        }
    }
};

test "HttpTransport.init validates URL scheme, host, and header names/values" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectError(error.InvalidUrl, HttpTransport.init(allocator, io, .{ .url = "not a url" }));
    try std.testing.expectError(error.UnsupportedUrlScheme, HttpTransport.init(allocator, io, .{ .url = "ftp://example.com/mcp" }));
    try std.testing.expectError(error.UnsupportedUrlScheme, HttpTransport.init(allocator, io, .{ .url = "file:///tmp/mcp" }));
    try std.testing.expectError(error.InvalidUrl, HttpTransport.init(allocator, io, .{ .url = "http:///missing-host" }));

    try std.testing.expectError(error.InvalidHeader, HttpTransport.init(allocator, io, .{
        .url = "http://127.0.0.1:8000/mcp",
        .headers = &.{.{ .name = "", .value = "v" }},
    }));
    try std.testing.expectError(error.InvalidHeader, HttpTransport.init(allocator, io, .{
        .url = "http://127.0.0.1:8000/mcp",
        .headers = &.{.{ .name = "Bad:Name", .value = "v" }},
    }));
    try std.testing.expectError(error.InvalidHeader, HttpTransport.init(allocator, io, .{
        .url = "http://127.0.0.1:8000/mcp",
        .headers = &.{.{ .name = "Bad Name", .value = "v" }},
    }));
    try std.testing.expectError(error.InvalidHeader, HttpTransport.init(allocator, io, .{
        .url = "http://127.0.0.1:8000/mcp",
        .headers = &.{.{ .name = "X-Test", .value = "val\r\nInjected: yes" }},
    }));
}

test "HttpTransport JSON flow: headers, Mcp-Session-Id, MCP-Protocol-Version, concurrent calls, and DELETE on close" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const srv = try MockHttpMcpServer.start(allocator, io, .json_ok);
    defer srv.stop();

    const url = try srv.urlAlloc(allocator);
    defer allocator.free(url);

    // Use a shared std.http.Client to verify borrowed-client lifecycle too.
    var shared_http: http.Client = .{ .allocator = allocator, .io = io };
    defer shared_http.deinit();

    const transport = try HttpTransport.init(allocator, io, .{
        .url = url,
        .http_client = &shared_http,
        .headers = &.{
            .{ .name = "Authorization", .value = "Bearer tok-123" },
            .{ .name = "X-Custom", .value = "val-42" },
            // Transport-managed headers must be ignored rather than overriding transport defaults.
            .{ .name = "Accept", .value = "text/plain" },
            .{ .name = "Mcp-Session-Id", .value = "spoofed" },
        },
    });
    defer transport.deinit(io);

    const client = try Client.init(allocator, io, transport.asTransport(), .{});
    defer client.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const init_res = try client.initialize(arena.allocator());
    try std.testing.expectEqualStrings("2025-06-18", init_res.protocolVersion);

    const tools = try client.listTools(arena.allocator());
    try std.testing.expectEqual(@as(usize, 1), tools.len);
    try std.testing.expectEqualStrings("echo", tools[0].name);

    // Run two concurrent tools/call requests simultaneously.
    const Caller = struct {
        fn call(c: *Client, alloc: Allocator, text: []const u8) ![]u8 {
            var a = std.heap.ArenaAllocator.init(alloc);
            defer a.deinit();
            var obj: std.json.ObjectMap = .empty;
            try obj.put(a.allocator(), "msg", .{ .string = text });
            const outcome = try c.callTool(a.allocator(), "echo", .{ .object = obj });
            return try alloc.dupe(u8, outcome.ok.content[0].text.text);
        }
    };

    var f1 = try io.concurrent(Caller.call, .{ client, allocator, "one" });
    var f2 = try io.concurrent(Caller.call, .{ client, allocator, "two" });
    const r1 = try f1.await(io);
    defer allocator.free(r1);
    const r2 = try f2.await(io);
    defer allocator.free(r2);

    try std.testing.expectEqualStrings("echo:one", r1);
    try std.testing.expectEqualStrings("echo:two", r2);

    transport.close(io);

    try std.testing.expect(srv.saw_auth_header);
    try std.testing.expect(srv.saw_custom_header);
    try std.testing.expect(srv.saw_session_id_on_initialized);
    try std.testing.expect(srv.saw_protocol_version);
    try std.testing.expect(srv.saw_session_id_on_list);
    try std.testing.expect(srv.delete_received);
}

test "HttpTransport SSE flow handles priming events and mid-stream server ping without deadlock" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const srv = try MockHttpMcpServer.start(allocator, io, .sse_with_ping);
    defer srv.stop();

    const url = try srv.urlAlloc(allocator);
    defer allocator.free(url);

    // Test with owned fallback http_client (http_client = null).
    const transport = try HttpTransport.init(allocator, io, .{ .url = url });
    defer transport.deinit(io);

    const client = try Client.init(allocator, io, transport.asTransport(), .{});
    defer client.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    _ = try client.initialize(arena.allocator());
    const tools = try client.listTools(arena.allocator());
    try std.testing.expectEqual(@as(usize, 1), tools.len);

    var args_obj: std.json.ObjectMap = .empty;
    try args_obj.put(arena.allocator(), "msg", .{ .string = "streamed" });
    const outcome = try client.callTool(arena.allocator(), "echo", .{ .object = args_obj });
    try std.testing.expectEqualStrings("echo:streamed", outcome.ok.content[0].text.text);
    try std.testing.expect(srv.saw_ping_reply);
}

test "HttpTransport handles HTTP 400 JSON-RPC error, 404 session expiry, 405 DELETE, 500 plain, 202 on request, and hung cancellation" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. HTTP 400 carrying a valid JSON-RPC error delivers .rpc_error without killing the transport.
    {
        const srv = try MockHttpMcpServer.start(allocator, io, .status_400_jsonrpc_err);
        defer srv.stop();
        const url = try srv.urlAlloc(allocator);
        defer allocator.free(url);

        const transport = try HttpTransport.init(allocator, io, .{ .url = url });
        defer transport.deinit(io);
        const client = try Client.init(allocator, io, transport.asTransport(), .{});
        defer client.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        _ = try client.initialize(arena.allocator());

        const outcome = try client.callTool(arena.allocator(), "echo", .{ .object = .empty });
        try std.testing.expect(outcome == .rpc_error);
        try std.testing.expectEqual(@as(i64, -32602), outcome.rpc_error.code);
        try std.testing.expectEqualStrings("Bad tool args", outcome.rpc_error.message);

        // Transport is still healthy for subsequent requests and preserved its original session ID.
        const tools = try client.listTools(arena.allocator());
        try std.testing.expectEqual(@as(usize, 1), tools.len);
        try std.testing.expect(srv.saw_session_id_on_list);
    }

    // 2. HTTP 404 with active session returns TransportClosed and clears session_id (no doomed DELETE).
    {
        const srv = try MockHttpMcpServer.start(allocator, io, .status_404_after_init);
        defer srv.stop();
        const url = try srv.urlAlloc(allocator);
        defer allocator.free(url);

        const transport = try HttpTransport.init(allocator, io, .{ .url = url });
        defer transport.deinit(io);
        const client = try Client.init(allocator, io, transport.asTransport(), .{});
        defer client.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        _ = try client.initialize(arena.allocator());
        try std.testing.expectError(error.TransportClosed, client.listTools(arena.allocator()));
        transport.close(io);
        try std.testing.expect(!srv.delete_received);
    }

    // 3. HTTP 405 on DELETE is ignored cleanly during close.
    {
        const srv = try MockHttpMcpServer.start(allocator, io, .delete_405);
        defer srv.stop();
        const url = try srv.urlAlloc(allocator);
        defer allocator.free(url);

        const transport = try HttpTransport.init(allocator, io, .{ .url = url });
        defer transport.deinit(io);
        const client = try Client.init(allocator, io, transport.asTransport(), .{});
        defer client.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        _ = try client.initialize(arena.allocator());
        transport.close(io);
        try std.testing.expect(srv.delete_received);
    }

    // 4. Non-JSON HTTP 500 fails fast with ReceiveFailed.
    {
        const srv = try MockHttpMcpServer.start(allocator, io, .status_500_plain);
        defer srv.stop();
        const url = try srv.urlAlloc(allocator);
        defer allocator.free(url);

        const transport = try HttpTransport.init(allocator, io, .{ .url = url });
        defer transport.deinit(io);
        const client = try Client.init(allocator, io, transport.asTransport(), .{});
        defer client.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        try std.testing.expectError(error.ReceiveFailed, client.initialize(arena.allocator()));
    }

    // 5. HTTP 202 on a JSON-RPC request fails fast with ReceiveFailed.
    {
        const srv = try MockHttpMcpServer.start(allocator, io, .status_202_on_request);
        defer srv.stop();
        const url = try srv.urlAlloc(allocator);
        defer allocator.free(url);

        const transport = try HttpTransport.init(allocator, io, .{ .url = url });
        defer transport.deinit(io);
        const client = try Client.init(allocator, io, transport.asTransport(), .{});
        defer client.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        try std.testing.expectError(error.ReceiveFailed, client.initialize(arena.allocator()));
    }

    // 6. Hung POST is cancelled cleanly by close/deinit without leaking connections or memory.
    {
        const srv = try MockHttpMcpServer.start(allocator, io, .hang_on_call);
        defer srv.stop();
        const url = try srv.urlAlloc(allocator);
        defer allocator.free(url);

        const transport = try HttpTransport.init(allocator, io, .{ .url = url, .close_timeout_ms = 200 });
        defer transport.deinit(io);
        const client = try Client.init(allocator, io, transport.asTransport(), .{ .call_timeout_ms = 5_000 });
        defer client.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        _ = try client.initialize(arena.allocator());

        const Caller = struct {
            fn run(c: *Client, alloc: Allocator) Client.Error!void {
                var a = std.heap.ArenaAllocator.init(alloc);
                defer a.deinit();
                _ = try c.callTool(a.allocator(), "echo", .{ .object = .empty });
            }
        };

        var call_fut = try io.concurrent(Caller.run, .{ client, allocator });
        try io.sleep(.fromMilliseconds(30), .awake);
        transport.close(io);
        try std.testing.expectError(error.TransportClosed, call_fut.await(io));
    }
}
