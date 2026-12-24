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

const ContentKind = enum {
    json,
    event_stream,
    none,
    other,
};

const CustomHeaders = struct {
    authorization: ?[]u8 = null,
    user_agent: ?[]u8 = null,
    extra: []http.Header = &.{},

    fn init(allocator: Allocator, raw_headers: []const Header) InitError!CustomHeaders {
        var result: CustomHeaders = .{};
        errdefer result.deinit(allocator);

        var extra_list: std.ArrayList(http.Header) = .empty;
        errdefer {
            for (extra_list.items) |h| {
                allocator.free(h.name);
                allocator.free(h.value);
            }
            extra_list.deinit(allocator);
        }

        for (raw_headers) |hdr| {
            if (!isValidHeaderName(hdr.name) or !isValidHeaderValue(hdr.value)) {
                return error.InvalidHeader;
            }
            if (isTransportManagedHeader(hdr.name)) continue;

            if (std.ascii.eqlIgnoreCase(hdr.name, "authorization")) {
                const copy = try allocator.dupe(u8, hdr.value);
                if (result.authorization) |old| allocator.free(old);
                result.authorization = copy;
                continue;
            }
            if (std.ascii.eqlIgnoreCase(hdr.name, "user-agent")) {
                const copy = try allocator.dupe(u8, hdr.value);
                if (result.user_agent) |old| allocator.free(old);
                result.user_agent = copy;
                continue;
            }

            const name_copy = try allocator.dupe(u8, hdr.name);
            errdefer allocator.free(name_copy);
            const value_copy = try allocator.dupe(u8, hdr.value);
            errdefer allocator.free(value_copy);
            try extra_list.append(allocator, .{ .name = name_copy, .value = value_copy });
        }

        result.extra = try extra_list.toOwnedSlice(allocator);
        return result;
    }

    fn deinit(self: *const CustomHeaders, allocator: Allocator) void {
        if (self.authorization) |a| allocator.free(a);
        if (self.user_agent) |ua| allocator.free(ua);
        for (self.extra) |h| {
            allocator.free(h.name);
            allocator.free(h.value);
        }
        if (self.extra.len > 0) allocator.free(self.extra);
    }

    fn stdHeaders(self: *const CustomHeaders, content_type: http.Client.Request.Headers.Value) http.Client.Request.Headers {
        return .{
            .content_type = content_type,
            .accept_encoding = .{ .override = "identity" },
            .authorization = if (self.authorization) |a| .{ .override = a } else .default,
            .user_agent = if (self.user_agent) |ua| .{ .override = ua } else .default,
        };
    }

    fn buildExtra(
        self: *const CustomHeaders,
        allocator: Allocator,
        include_accept: bool,
        session_id: ?[]const u8,
        protocol_version: ?[]const u8,
    ) Allocator.Error![]http.Header {
        const count = self.extra.len +
            @as(usize, @intFromBool(include_accept)) +
            @as(usize, @intFromBool(session_id != null)) +
            @as(usize, @intFromBool(protocol_version != null));
        const out = try allocator.alloc(http.Header, count);
        var i: usize = 0;
        if (include_accept) {
            out[i] = .{ .name = "Accept", .value = "application/json, text/event-stream" };
            i += 1;
        }
        if (session_id) |sid| {
            out[i] = .{ .name = "Mcp-Session-Id", .value = sid };
            i += 1;
        }
        if (protocol_version) |pv| {
            out[i] = .{ .name = "MCP-Protocol-Version", .value = pv };
            i += 1;
        }
        @memcpy(out[i..], self.extra);
        return out;
    }
};

const SessionState = struct {
    const Snapshot = struct {
        session_id: ?[]u8,
        protocol_version: ?[]u8,

        fn deinit(self: Snapshot, allocator: Allocator) void {
            if (self.session_id) |s| allocator.free(s);
            if (self.protocol_version) |p| allocator.free(p);
        }
    };

    mutex: Io.Mutex = .init,
    session_id: ?[]u8 = null,
    protocol_version: ?[]u8 = null,

    fn deinit(self: *SessionState, allocator: Allocator) void {
        if (self.session_id) |s| allocator.free(s);
        if (self.protocol_version) |p| allocator.free(p);
    }

    fn snapshot(self: *SessionState, allocator: Allocator, io: Io) Allocator.Error!Snapshot {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        const sid = if (self.session_id) |s| try allocator.dupe(u8, s) else null;
        errdefer if (sid) |s| allocator.free(s);
        const proto = if (self.protocol_version) |p| try allocator.dupe(u8, p) else null;
        return .{ .session_id = sid, .protocol_version = proto };
    }

    fn setSessionId(self: *SessionState, allocator: Allocator, io: Io, new_id: []const u8) Allocator.Error!void {
        if (!isValidSessionId(new_id)) return;
        const copy = try allocator.dupe(u8, new_id);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.session_id) |old| allocator.free(old);
        self.session_id = copy;
    }

    fn clearSessionId(self: *SessionState, allocator: Allocator, io: Io) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.session_id) |old| {
            allocator.free(old);
            self.session_id = null;
        }
    }

    fn setProtocolVersion(self: *SessionState, allocator: Allocator, io: Io, version: []const u8) Allocator.Error!void {
        if (!isValidHeaderValue(version)) return;
        const copy = try allocator.dupe(u8, version);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.protocol_version) |old| allocator.free(old);
        self.protocol_version = copy;
    }
};

const Inbox = struct {
    mutex: Io.Mutex = .init,
    cond: Io.Condition = .init,
    messages: std.ArrayList([]u8) = .empty,
    closed: bool = false,
    fatal_err: ?Transport.Error = null,

    fn deinit(self: *Inbox, allocator: Allocator) void {
        for (self.messages.items) |msg| allocator.free(msg);
        self.messages.deinit(allocator);
    }

    /// Takes ownership of `raw_json`. Returns `false` if already closed.
    fn push(self: *Inbox, allocator: Allocator, io: Io, raw_json: []u8) Allocator.Error!bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        if (self.closed) {
            allocator.free(raw_json);
            return false;
        }
        self.messages.append(allocator, raw_json) catch {
            allocator.free(raw_json);
            return error.OutOfMemory;
        };
        self.cond.signal(io);
        return true;
    }

    fn pop(self: *Inbox, io: Io) Transport.Error![]u8 {
        try self.mutex.lock(io);
        defer self.mutex.unlock(io);

        while (self.messages.items.len == 0) {
            if (self.closed) return error.TransportClosed;
            if (self.fatal_err) |e| return e;
            try self.cond.wait(io, &self.mutex);
        }
        return self.messages.orderedRemove(0);
    }

    fn fail(self: *Inbox, io: Io, err: Transport.Error) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        if (self.closed) return;
        if (self.fatal_err == null) self.fatal_err = err;
        self.cond.broadcast(io);
    }

    /// Marks the inbox closed and wakes all waiters. Returns `false` if already closed.
    fn markClosed(self: *Inbox, io: Io) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        if (self.closed) return false;
        self.closed = true;
        self.cond.broadcast(io);
        return true;
    }

    fn isClosed(self: *Inbox, io: Io) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.closed;
    }
};

allocator: Allocator,
io: Io,
transport: Transport,
owned_http_client: ?http.Client,
http_client: *http.Client,
url_owned: []u8,
uri: std.Uri,
headers: CustomHeaders,
max_message_bytes: usize,
close_timeout_ms: u64,
session: SessionState,
inbox: Inbox,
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

    const headers = try CustomHeaders.init(allocator, options.headers);
    errdefer headers.deinit(allocator);

    const self = try allocator.create(HttpTransport);
    self.* = .{
        .allocator = allocator,
        .io = io,
        .transport = .{ .vtable = &vtable },
        .owned_http_client = if (options.http_client == null) .{ .allocator = allocator, .io = io } else null,
        .http_client = undefined,
        .url_owned = url_owned,
        .uri = uri,
        .headers = headers,
        .max_message_bytes = options.max_message_bytes,
        .close_timeout_ms = options.close_timeout_ms,
        .session = .{},
        .inbox = .{},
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

    // Hold `inbox.mutex` across `task_group.concurrent` so `close()` cannot finish
    // `task_group.cancel()` before this fiber is registered.
    self.inbox.mutex.lockUncancelable(io);
    defer self.inbox.mutex.unlock(io);

    if (self.inbox.closed) return error.TransportClosed;
    if (self.inbox.fatal_err) |e| return e;

    self.task_group.concurrent(io, executePost, .{ self, body, payload.expects_response }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SendFailed,
    };
}

/// Waits for and parses the next incoming JSON-RPC 2.0 message into `arena`.
pub fn receive(self: *HttpTransport, arena: Allocator) Transport.Error!json_rpc.IncomingMessage {
    const raw_json = try self.inbox.pop(self.io);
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
}

/// Stores the negotiated MCP protocol version so subsequent requests include `MCP-Protocol-Version`.
pub fn setProtocolVersion(self: *HttpTransport, io: Io, version: []const u8) Allocator.Error!void {
    try self.session.setProtocolVersion(self.allocator, io, version);
}

/// Idempotently closes the transport, cancels and joins all in-flight HTTP POST fibers,
/// and sends a best-effort HTTP `DELETE` when an `Mcp-Session-Id` is active.
pub fn close(self: *HttpTransport, io: Io) void {
    const old_cancel_protect = io.swapCancelProtection(.blocked);
    defer _ = io.swapCancelProtection(old_cancel_protect);

    self.close_mutex.lockUncancelable(io);
    defer self.close_mutex.unlock(io);

    if (!self.inbox.markClosed(io)) return;

    // Cancel and join every in-flight POST fiber so all active HTTP requests release
    // their pooled connections cleanly before we issue DELETE or deinit `http_client`.
    self.task_group.cancel(io);
    self.terminateSessionBestEffort(io);
}

/// Closes the transport (if still open) and frees all owned resources.
pub fn deinit(self: *HttpTransport, io: Io) void {
    self.close(io);

    self.inbox.deinit(self.allocator);
    self.session.deinit(self.allocator);
    self.headers.deinit(self.allocator);
    self.allocator.free(self.url_owned);

    if (self.owned_http_client) |*owned| {
        owned.deinit();
    }

    self.allocator.destroy(self);
}

fn fromTransport(t: *Transport) *HttpTransport {
    return @alignCast(@fieldParentPtr("transport", t));
}

fn sendImpl(t: *Transport, io: Io, payload: Transport.JsonPayload) Transport.Error!void {
    return fromTransport(t).send(io, payload);
}

fn receiveImpl(t: *Transport, arena: Allocator) Transport.Error!json_rpc.IncomingMessage {
    return fromTransport(t).receive(arena);
}

fn closeImpl(t: *Transport, io: Io) void {
    fromTransport(t).close(io);
}

fn deinitImpl(t: *Transport, io: Io) void {
    fromTransport(t).deinit(io);
}

fn setProtocolVersionImpl(t: *Transport, io: Io, version: []const u8) Allocator.Error!void {
    return fromTransport(t).setProtocolVersion(io, version);
}

fn executePost(self: *HttpTransport, body: []u8, expects_response: bool) Io.Cancelable!void {
    defer self.allocator.free(body);
    self.runPost(body, expects_response) catch |err| {
        if (err == error.Canceled) return error.Canceled;
        self.inbox.fail(self.io, err);
    };
}

fn runPost(self: *HttpTransport, body: []u8, expects_response: bool) Transport.Error!void {
    const io = self.io;
    const snap = try self.session.snapshot(self.allocator, io);
    defer snap.deinit(self.allocator);

    const req_headers = try self.headers.buildExtra(self.allocator, true, snap.session_id, snap.protocol_version);
    defer self.allocator.free(req_headers);

    var req: http.Client.Request = undefined;
    var failed_stage: common.http.Stage = .connect;
    var response = common.http.sendAndReceiveHead(self.http_client, .POST, self.uri, &req, .{
        .request_options = .{
            .redirect_behavior = .not_allowed,
            .headers = self.headers.stdHeaders(.{ .override = "application/json" }),
            .extra_headers = req_headers,
        },
        .payload = body,
        .failed_stage = &failed_stage,
    }) catch |err| return switch (failed_stage) {
        .connect => self.mapPostIoError(err, error.SendFailed, "POST connect failed"),
        .send => self.mapPostIoError(err, error.SendFailed, "POST send failed"),
        .receive_head => self.mapPostIoError(err, error.ReceiveFailed, "POST receiveHead failed"),
    };

    var keep_conn = false;
    defer {
        if (!keep_conn) {
            if (req.connection) |conn| conn.closing = true;
        }
        req.deinit();
    }

    // Extract header metadata before `response.reader()` invalidates `response.head` strings.
    const status = response.head.status;
    const content_kind = classifyContentType(response.head.content_type);

    if (status.class() == .success) {
        try self.captureSessionId(response.head);
    }

    if (status == .accepted or status == .no_content) {
        keep_conn = true;
        if (expects_response) {
            std.log.warn("MCP HTTP server returned {d} for a JSON-RPC request ({s})", .{ @backingInt(status), self.url_owned });
            return error.ReceiveFailed;
        }
        return;
    }

    if (status.class() != .success) {
        return self.handleNonSuccessResponse(&response, status, content_kind, snap.session_id != null, &keep_conn);
    }

    var transfer_buf: [4096]u8 = undefined;
    const body_reader = response.reader(&transfer_buf);

    switch (content_kind) {
        .json => try self.readJsonResponse(body_reader, expects_response, &keep_conn),
        .event_stream => try self.readSseResponse(body_reader, expects_response, &keep_conn),
        .none, .other => if (expects_response) {
            const reason = if (content_kind == .none) "missing" else "unsupported";
            std.log.warn("MCP HTTP 200 response had {s} Content-Type ({s})", .{ reason, self.url_owned });
            return error.ReceiveFailed;
        },
    }
}

fn mapPostIoError(
    self: *HttpTransport,
    err: anyerror,
    fallback: Transport.Error,
    comptime label: []const u8,
) Transport.Error!void {
    if (err == error.Canceled) return error.Canceled;
    try self.io.checkCancel();
    if (self.inbox.isClosed(self.io)) return;
    if (err == error.OutOfMemory) return error.OutOfMemory;
    std.log.warn("MCP HTTP " ++ label ++ " ({s}): {s}", .{ self.url_owned, @errorName(err) });
    return fallback;
}

fn captureSessionId(self: *HttpTransport, head: http.Client.Response.Head) Allocator.Error!void {
    var header_it = head.iterateHeaders();
    while (header_it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "mcp-session-id")) {
            try self.session.setSessionId(self.allocator, self.io, h.value);
        }
    }
}

fn handleNonSuccessResponse(
    self: *HttpTransport,
    response: *http.Client.Response,
    status: http.Status,
    content_kind: ContentKind,
    had_session: bool,
    keep_conn: *bool,
) Transport.Error!void {
    if (status == .not_found and had_session) {
        self.session.clearSessionId(self.allocator, self.io);
        if (!self.inbox.isClosed(self.io)) {
            std.log.warn("MCP HTTP session expired or not found (404) at {s}", .{self.url_owned});
        }
        return error.TransportClosed;
    }

    if (content_kind == .json) {
        if (try self.tryDeliverJsonRpcError(response, keep_conn)) return;
    }

    if (!self.inbox.isClosed(self.io)) {
        std.log.warn("MCP HTTP server returned status {d} ({s})", .{ @backingInt(status), self.url_owned });
    }
    return error.ReceiveFailed;
}

/// Attempts to deliver a JSON-RPC error payload from a non-2xx JSON response.
/// Returns `true` if handled (delivered or transport closed) and `false` to fall back
/// to failing the transport with `error.ReceiveFailed`.
fn tryDeliverJsonRpcError(
    self: *HttpTransport,
    response: *http.Client.Response,
    keep_conn: *bool,
) Transport.Error!bool {
    var transfer_buf: [4096]u8 = undefined;
    const raw_body = self.readBoundedBody(response.reader(&transfer_buf)) catch |err| {
        try self.io.checkCancel();
        if (self.inbox.isClosed(self.io)) return true;
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return false;
    };
    keep_conn.* = true;

    const trimmed = std.mem.trim(u8, raw_body, " \t\r\n");
    if (trimmed.len > 0) {
        const is_rpc_err = self.isValidJsonRpcErrorBody(trimmed) catch |err| {
            self.allocator.free(raw_body);
            return err;
        };
        if (is_rpc_err) {
            _ = try self.inbox.push(self.allocator, self.io, raw_body);
            return true;
        }
    }

    self.allocator.free(raw_body);
    return false;
}

fn readJsonResponse(
    self: *HttpTransport,
    body_reader: *Io.Reader,
    expects_response: bool,
    keep_conn: *bool,
) Transport.Error!void {
    const raw_body = self.readBoundedBody(body_reader) catch |err|
        return self.mapPostIoError(err, error.ReceiveFailed, "failed reading JSON response");
    keep_conn.* = true;

    const delivered = try self.enqueueJsonPayload(raw_body);
    if (expects_response and delivered == 0 and !self.inbox.isClosed(self.io)) {
        return error.ReceiveFailed;
    }
}

fn readSseResponse(
    self: *HttpTransport,
    body_reader: *Io.Reader,
    expects_response: bool,
    keep_conn: *bool,
) Transport.Error!void {
    var sse = SseReader.initWithOptions(self.allocator, body_reader, .{
        .max_event_bytes = self.max_message_bytes,
    });
    defer sse.deinit();

    var delivered: usize = 0;
    while (true) {
        const maybe_ev = sse.nextEvent() catch |err|
            return self.mapPostIoError(err, error.ReceiveFailed, "SSE stream error");
        const ev = maybe_ev orelse break;
        if (!std.mem.eql(u8, ev.event_type, "message")) continue;

        const data_copy = try self.allocator.dupe(u8, ev.data);
        delivered += try self.enqueueJsonPayload(data_copy);
    }
    keep_conn.* = true;

    if (expects_response and delivered == 0 and !self.inbox.isClosed(self.io)) {
        std.log.warn("MCP HTTP SSE stream ended without a response ({s})", .{self.url_owned});
        return error.ReceiveFailed;
    }
}

/// Takes ownership of `raw_body`, enqueuing either a single JSON-RPC message or each
/// item of a JSON-RPC batch array (for MCP `2025-03-26` compatibility).
/// Returns the number of enqueued messages.
fn enqueueJsonPayload(self: *HttpTransport, raw_body: []u8) Allocator.Error!usize {
    const trimmed = std.mem.trim(u8, raw_body, " \t\r\n");
    if (trimmed.len == 0) {
        self.allocator.free(raw_body);
        return 0;
    }

    if (trimmed[0] == '[') {
        var temp_arena = std.heap.ArenaAllocator.init(self.allocator);
        defer temp_arena.deinit();

        const maybe_parsed: ?std.json.Value = std.json.parseFromSliceLeaky(
            std.json.Value,
            temp_arena.allocator(),
            trimmed,
            .{},
        ) catch |err| switch (err) {
            error.OutOfMemory => {
                self.allocator.free(raw_body);
                return error.OutOfMemory;
            },
            else => null,
        };

        if (maybe_parsed) |parsed| if (parsed == .array) {
            defer self.allocator.free(raw_body);
            var count: usize = 0;
            for (parsed.array.items) |elem| {
                const elem_json = try common.json.stringifyAlloc(self.allocator, elem, .{});
                if (!try self.inbox.push(self.allocator, self.io, elem_json)) return count;
                count += 1;
            }
            return count;
        };
    }

    return if (try self.inbox.push(self.allocator, self.io, raw_body)) 1 else 0;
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

fn terminateSessionBestEffort(self: *HttpTransport, io: Io) void {
    if (self.close_timeout_ms == 0) return;

    const snap = self.session.snapshot(self.allocator, io) catch return;
    defer snap.deinit(self.allocator);
    const sid = snap.session_id orelse return;

    var done_event: Io.Event = .unset;
    var del_fut = io.concurrent(sendDeleteSession, .{ self, sid, snap.protocol_version, &done_event }) catch return;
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
}

fn sendDeleteSession(self: *HttpTransport, session_id: []const u8, protocol_version: ?[]const u8, done_event: *Io.Event) void {
    // Allow `close()`'s timeout to cancel a hung DELETE request.
    _ = self.io.swapCancelProtection(.unblocked);
    defer done_event.set(self.io);

    const req_headers = self.headers.buildExtra(self.allocator, false, session_id, protocol_version) catch return;
    defer self.allocator.free(req_headers);

    var req: http.Client.Request = undefined;
    _ = common.http.sendAndReceiveHead(self.http_client, .DELETE, self.uri, &req, .{
        .request_options = .{
            .redirect_behavior = .not_allowed,
            .headers = self.headers.stdHeaders(.omit),
            .extra_headers = req_headers,
        },
    }) catch return;
    // Close teardown connections rather than draining potentially large/slow DELETE or 405 bodies.
    common.http.abortRequest(&req);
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

const FakeHttpServer = @import("testing/FakeHttpServer.zig");

const TestHarness = struct {
    allocator: Allocator,
    io: Io,
    srv: *FakeHttpServer,
    url: []u8,
    transport: *HttpTransport,
    client: *Client,
    arena: std.heap.ArenaAllocator,

    const InitOpts = struct {
        headers: []const Header = &.{},
        http_client: ?*http.Client = null,
        close_timeout_ms: u64 = 2_000,
        call_timeout_ms: ?u64 = 60_000,
    };

    fn init(allocator: Allocator, io: Io, mode: FakeHttpServer.Mode, opts: InitOpts) !TestHarness {
        const srv = try FakeHttpServer.start(allocator, io, mode);
        errdefer srv.stop();
        const url = try srv.urlAlloc(allocator);
        errdefer allocator.free(url);
        const transport = try HttpTransport.init(allocator, io, .{
            .url = url,
            .headers = opts.headers,
            .http_client = opts.http_client,
            .close_timeout_ms = opts.close_timeout_ms,
        });
        errdefer transport.deinit(io);
        const client = try Client.init(allocator, io, transport.asTransport(), .{
            .call_timeout_ms = opts.call_timeout_ms,
        });
        return .{
            .allocator = allocator,
            .io = io,
            .srv = srv,
            .url = url,
            .transport = transport,
            .client = client,
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
    }

    fn deinit(self: *TestHarness) void {
        self.arena.deinit();
        self.client.deinit();
        self.transport.deinit(self.io);
        self.allocator.free(self.url);
        self.srv.stop();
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

    // Use a shared std.http.Client to verify borrowed-client lifecycle too.
    var shared_http: http.Client = .{ .allocator = allocator, .io = io };
    defer shared_http.deinit();

    var h = try TestHarness.init(allocator, io, .json_ok, .{
        .http_client = &shared_http,
        .headers = &.{
            .{ .name = "Authorization", .value = "Bearer tok-123" },
            .{ .name = "X-Custom", .value = "val-42" },
            // Transport-managed headers must be ignored rather than overriding transport defaults.
            .{ .name = "Accept", .value = "text/plain" },
            .{ .name = "Mcp-Session-Id", .value = "spoofed" },
        },
    });
    defer h.deinit();

    const init_res = try h.client.initialize(h.arena.allocator());
    try std.testing.expectEqualStrings("2025-06-18", init_res.protocolVersion);

    const tools = try h.client.listTools(h.arena.allocator());
    try std.testing.expectEqual(@as(usize, 1), tools.len);
    try std.testing.expectEqualStrings("echo", tools[0].name);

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

    var f1 = try io.concurrent(Caller.call, .{ h.client, allocator, "one" });
    var f2 = try io.concurrent(Caller.call, .{ h.client, allocator, "two" });
    const r1 = try f1.await(io);
    defer allocator.free(r1);
    const r2 = try f2.await(io);
    defer allocator.free(r2);

    try std.testing.expectEqualStrings("echo:one", r1);
    try std.testing.expectEqualStrings("echo:two", r2);

    h.transport.close(io);

    try std.testing.expect(h.srv.saw_auth_header);
    try std.testing.expect(h.srv.saw_custom_header);
    try std.testing.expect(h.srv.saw_session_id_on_initialized);
    try std.testing.expect(h.srv.saw_protocol_version);
    try std.testing.expect(h.srv.saw_session_id_on_list);
    try std.testing.expect(h.srv.delete_received);
}

test "HttpTransport SSE flow handles priming events and mid-stream server ping without deadlock" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // Test with owned fallback http_client (http_client = null).
    var h = try TestHarness.init(allocator, io, .sse_with_ping, .{});
    defer h.deinit();

    _ = try h.client.initialize(h.arena.allocator());
    const tools = try h.client.listTools(h.arena.allocator());
    try std.testing.expectEqual(@as(usize, 1), tools.len);

    var args_obj: std.json.ObjectMap = .empty;
    try args_obj.put(h.arena.allocator(), "msg", .{ .string = "streamed" });
    const outcome = try h.client.callTool(h.arena.allocator(), "echo", .{ .object = args_obj });
    try std.testing.expectEqualStrings("echo:streamed", outcome.ok.content[0].text.text);
    try std.testing.expect(h.srv.saw_ping_reply);
}

test "HttpTransport delivers HTTP 400 JSON-RPC error without killing transport or overwriting session ID" {
    var h = try TestHarness.init(std.testing.allocator, std.testing.io, .status_400_jsonrpc_err, .{});
    defer h.deinit();

    _ = try h.client.initialize(h.arena.allocator());

    const outcome = try h.client.callTool(h.arena.allocator(), "echo", .{ .object = .empty });
    try std.testing.expect(outcome == .rpc_error);
    try std.testing.expectEqual(@as(i64, -32602), outcome.rpc_error.code);
    try std.testing.expectEqualStrings("Bad tool args", outcome.rpc_error.message);

    // Transport is still healthy for subsequent requests and preserved its original session ID.
    const tools = try h.client.listTools(h.arena.allocator());
    try std.testing.expectEqual(@as(usize, 1), tools.len);
    try std.testing.expect(h.srv.saw_session_id_on_list);
}

test "HttpTransport treats HTTP 404 with active session as TransportClosed and skips DELETE" {
    var h = try TestHarness.init(std.testing.allocator, std.testing.io, .status_404_after_init, .{});
    defer h.deinit();

    _ = try h.client.initialize(h.arena.allocator());
    try std.testing.expectError(error.TransportClosed, h.client.listTools(h.arena.allocator()));
    h.transport.close(std.testing.io);
    try std.testing.expect(!h.srv.delete_received);
}

test "HttpTransport ignores HTTP 405 on teardown DELETE" {
    var h = try TestHarness.init(std.testing.allocator, std.testing.io, .delete_405, .{});
    defer h.deinit();

    _ = try h.client.initialize(h.arena.allocator());
    h.transport.close(std.testing.io);
    try std.testing.expect(h.srv.delete_received);
}

test "HttpTransport fails fast on non-JSON HTTP 500" {
    var h = try TestHarness.init(std.testing.allocator, std.testing.io, .status_500_plain, .{});
    defer h.deinit();

    try std.testing.expectError(error.ReceiveFailed, h.client.initialize(h.arena.allocator()));
}

test "HttpTransport fails fast on HTTP 202 for a JSON-RPC request" {
    var h = try TestHarness.init(std.testing.allocator, std.testing.io, .status_202_on_request, .{});
    defer h.deinit();

    try std.testing.expectError(error.ReceiveFailed, h.client.initialize(h.arena.allocator()));
}

test "HttpTransport cancels hung POST cleanly on close" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var h = try TestHarness.init(allocator, io, .hang_on_call, .{
        .close_timeout_ms = 200,
        .call_timeout_ms = 5_000,
    });
    defer h.deinit();

    _ = try h.client.initialize(h.arena.allocator());

    const Caller = struct {
        fn run(c: *Client, alloc: Allocator) Client.Error!void {
            var a = std.heap.ArenaAllocator.init(alloc);
            defer a.deinit();
            _ = try c.callTool(a.allocator(), "echo", .{ .object = .empty });
        }
    };

    var call_fut = try io.concurrent(Caller.run, .{ h.client, allocator });
    try io.sleep(.fromMilliseconds(30), .awake);
    h.transport.close(io);
    try std.testing.expectError(error.TransportClosed, call_fut.await(io));
}

test "HttpTransport retries stale keep-alive socket on same transport and across shared http_client sessions" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var shared_http: http.Client = .{ .allocator = allocator, .io = io };
    defer shared_http.deinit();

    // Server closes each keep-alive TCP socket right after sending 1 response.
    const srv = try FakeHttpServer.start(allocator, io, .close_after_first_response);
    defer srv.stop();
    const url = try srv.urlAlloc(allocator);
    defer allocator.free(url);

    // Session 1: initialize + notifications/initialized + listTools all cross closed idle sockets.
    // Disable DELETE here so Session 1 leaves a stale pooled socket for Session 2 to recover from.
    {
        const transport = try HttpTransport.init(allocator, io, .{
            .url = url,
            .http_client = &shared_http,
            .close_timeout_ms = 0,
        });
        defer transport.deinit(io);
        const client = try Client.init(allocator, io, transport.asTransport(), .{});
        defer client.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();

        _ = try client.initialize(arena.allocator());
        try io.sleep(.fromMilliseconds(20), .awake);
        const tools = try client.listTools(arena.allocator());
        try std.testing.expectEqual(@as(usize, 1), tools.len);
        try std.testing.expectEqualStrings("echo", tools[0].name);
    }

    try io.sleep(.fromMilliseconds(20), .awake);

    // Session 2 (mirrors ACP session/new retry sharing the same std.http.Client):
    // must recover from the stale pooled socket left by Session 1, and its teardown
    // DELETE must also recover from the stale pooled socket left after `initialize`.
    {
        const transport = try HttpTransport.init(allocator, io, .{
            .url = url,
            .http_client = &shared_http,
        });
        defer transport.deinit(io);
        const client = try Client.init(allocator, io, transport.asTransport(), .{});
        defer client.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();

        const init_res = try client.initialize(arena.allocator());
        try std.testing.expectEqualStrings("2025-06-18", init_res.protocolVersion);
        try io.sleep(.fromMilliseconds(20), .awake);
        transport.close(io);
        try std.testing.expect(srv.delete_received);
    }
}

test "HttpTransport evicts multiple stale pooled sockets after concurrent tool calls" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var shared_http: http.Client = .{ .allocator = allocator, .io = io };
    defer shared_http.deinit();

    var h = try TestHarness.init(allocator, io, .barrier_two_calls_then_close, .{
        .http_client = &shared_http,
        .close_timeout_ms = 0,
    });
    defer h.deinit();

    _ = try h.client.initialize(h.arena.allocator());
    try h.transport.task_group.await(io);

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

    // Two concurrent tool calls occupy 2 sockets; server responds keep-alive and closes both.
    var f1 = try io.concurrent(Caller.call, .{ h.client, allocator, "one" });
    var f2 = try io.concurrent(Caller.call, .{ h.client, allocator, "two" });
    const r1 = try f1.await(io);
    defer allocator.free(r1);
    const r2 = try f2.await(io);
    defer allocator.free(r2);
    try std.testing.expectEqualStrings("echo:one", r1);
    try std.testing.expectEqualStrings("echo:two", r2);

    try std.testing.expectEqual(@as(usize, 2), shared_http.connection_pool.free_len);
    try io.sleep(.fromMilliseconds(20), .awake);

    // Next call must evict both stale pooled sockets and succeed on a fresh connection.
    const r3 = try Caller.call(h.client, allocator, "three");
    defer allocator.free(r3);
    try std.testing.expectEqualStrings("echo:three", r3);
}

test "HttpTransport does not retry a fresh connection closed before headers" {
    var h = try TestHarness.init(std.testing.allocator, std.testing.io, .close_fresh_connection_immediately, .{
        .close_timeout_ms = 0,
    });
    defer h.deinit();

    try std.testing.expectError(error.ReceiveFailed, h.client.initialize(h.arena.allocator()));
    try std.testing.expectEqual(@as(usize, 1), h.srv.accepted_connections);
}
