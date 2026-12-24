//! Shared `std.http.Client` helpers with transparent recovery from stale pooled
//! HTTP/1.1 keep-alive connections.
//!
//! Zig's `std.http.Client` keeps completed HTTP/1.1 connections in `connection_pool.free`
//! without probing whether the remote server has closed them after an idle timeout.
//! Because `std.http.Client.Connection` has no `reused` flag, callers that need safe
//! retry semantics (avoiding retries on freshly dialed connections where a non-idempotent
//! `POST` may already have executed) must acquire pooled sockets upfront via
//! `connection_pool.findConnection`.

const std = @import("std");

const Io = std.Io;
const http = std.http;

/// Phase of `sendAndReceiveHead` where an I/O or protocol error occurred.
pub const Stage = enum {
    connect,
    send,
    receive_head,
};

pub const SendOptions = struct {
    request_options: http.Client.RequestOptions = .{},
    /// Optional request body. When `null`, sends a bodiless request (`sendBodiless`).
    /// When non-null (including `""`), sends `Content-Length: payload.len` and writes the bytes.
    payload: ?[]const u8 = null,
    /// Auxiliary buffer passed to `Request.receiveHead` for redirect URI resolution.
    redirect_buffer: []u8 = &.{},
    /// Optional out-parameter populated with the failing stage when an error is returned.
    failed_stage: ?*Stage = null,
};

pub const SendAndReceiveHeadError = http.Client.RequestError || http.Client.Request.ReceiveHeadError || Io.Writer.Error;

fn failAt(out_stage: ?*Stage, stage: Stage, err: anytype) @TypeOf(err) {
    if (out_stage) |s| s.* = stage;
    return err;
}

fn closeAndRelease(client: *http.Client, conn: *http.Client.Connection) void {
    conn.closing = true;
    client.connection_pool.release(conn, client.io);
}

/// Resolves the `ConnectionPool.Criteria` that `std.http.Client.connect` uses for `uri`,
/// accounting for configured `http_proxy` / `https_proxy` settings.
fn resolvePoolCriteria(
    client: *const http.Client,
    uri: std.Uri,
    host_buf: *[Io.net.HostName.max_len]u8,
) ?http.Client.ConnectionPool.Criteria {
    const protocol = http.Client.Protocol.fromUri(uri) orelse return null;
    const host = Io.net.HostName.fromUri(uri, host_buf) catch return null;
    const port: u16 = uri.port orelse switch (protocol) {
        .plain => 80,
        .tls => 443,
    };

    const proxy = switch (protocol) {
        .plain => client.http_proxy,
        .tls => client.https_proxy,
    } orelse return .{ .host = host, .port = port, .protocol = protocol };

    // Match `std.http.Client.connect`: prevent proxying through itself.
    if (proxy.host.eql(host) and proxy.port == port and proxy.protocol == protocol) {
        return .{ .host = host, .port = port, .protocol = protocol };
    }
    if (proxy.supports_connect) {
        return .{ .host = host, .port = port, .protocol = proxy.protocol };
    }
    return .{ .host = proxy.host, .port = proxy.port, .protocol = proxy.protocol };
}

fn acquirePooledConnection(
    client: *http.Client,
    uri: std.Uri,
) Io.Cancelable!?*http.Client.Connection {
    var host_buf: [Io.net.HostName.max_len]u8 = undefined;
    const criteria = resolvePoolCriteria(client, uri, &host_buf) orelse return null;
    return try client.connection_pool.findConnection(client.io, criteria);
}

/// Closes and removes all remaining idle pooled connections matching `uri`.
///
/// Because `ConnectionPool.findConnection` selects the most-recently-used idle socket
/// first, if that socket has already timed out on the server, any older idle sockets
/// for the same target are almost certainly stale as well. Evicting them prevents a
/// retry from simply picking up the next dead socket after a burst of concurrent calls.
fn evictIdleConnections(client: *http.Client, uri: std.Uri) void {
    const io = client.io;
    const old_cancel = io.swapCancelProtection(.blocked);
    defer _ = io.swapCancelProtection(old_cancel);

    var host_buf: [Io.net.HostName.max_len]u8 = undefined;
    const criteria = resolvePoolCriteria(client, uri, &host_buf) orelse return;

    while (client.connection_pool.findConnection(io, criteria) catch null) |conn| {
        closeAndRelease(client, conn);
    }
}

fn isStaleSendError(maybe_conn: ?*const http.Client.Connection, err: anyerror) bool {
    if (err != error.WriteFailed) return false;
    const conn = maybe_conn orelse return false;
    const write_err = conn.stream_writer.err orelse return false;
    return switch (write_err) {
        error.ConnectionResetByPeer, error.SocketUnconnected => true,
        else => false,
    };
}

/// Deliberately excludes `error.HttpRequestTruncated` (partial headers received, meaning the
/// server started handling the request) and `error.Canceled`.
fn isStaleReceiveHeadError(maybe_conn: ?*const http.Client.Connection, err: anyerror) bool {
    if (err == error.HttpConnectionClosing) return true;
    if (err != error.ReadFailed) return false;
    const conn = maybe_conn orelse return false;
    const read_err = conn.getReadError() orelse return false;
    return switch (read_err) {
        error.ConnectionResetByPeer,
        error.SocketUnconnected,
        error.TlsConnectionTruncated,
        => true,
        else => false,
    };
}

fn sendRequestPayload(req: *http.Client.Request, payload: ?[]const u8) Io.Writer.Error!void {
    if (payload) |body| {
        req.transfer_encoding = .{ .content_length = body.len };
        var bw = try req.sendBodyUnflushed(&.{});
        try bw.writer.writeAll(body);
        try bw.end();
        try req.connection.?.flush();
    } else {
        try req.sendBodiless();
    }
}

fn sendOnce(
    client: *http.Client,
    method: http.Method,
    uri: std.Uri,
    out_req: *http.Client.Request,
    pooled_conn: ?*http.Client.Connection,
    opts: SendOptions,
    out_stale: ?*bool,
) SendAndReceiveHeadError!http.Client.Response {
    var req_opts = opts.request_options;
    if (pooled_conn) |c| req_opts.connection = c;

    out_req.* = blk: {
        errdefer if (pooled_conn) |c| closeAndRelease(client, c);
        break :blk client.request(method, uri, req_opts) catch |err|
            return failAt(opts.failed_stage, .connect, err);
    };
    errdefer {
        if (out_req.connection) |conn| conn.closing = true;
        out_req.deinit();
    }

    sendRequestPayload(out_req, opts.payload) catch |err| {
        if (out_stale) |stale| stale.* = isStaleSendError(out_req.connection, err);
        return failAt(opts.failed_stage, .send, err);
    };

    return out_req.receiveHead(opts.redirect_buffer) catch |err| {
        if (out_stale) |stale| {
            const same_attempt = out_req.connection == pooled_conn and
                out_req.redirect_behavior == req_opts.redirect_behavior;
            stale.* = same_attempt and isStaleReceiveHeadError(out_req.connection, err);
        }
        return failAt(opts.failed_stage, .receive_head, err);
    };
}

/// Closes and deinitializes an in-flight request without returning its connection to the pool.
pub fn abortRequest(req: anytype) void {
    const ReqType = std.meta.Child(@TypeOf(req));
    if (@hasField(ReqType, "connection")) {
        if (req.connection) |conn| conn.closing = true;
    }
    req.deinit();
}

/// Opens (or reuses) a connection, sends the HTTP request and optional `payload`, and reads
/// the response head into `out_req` / the returned `Response`.
///
/// For `*std.http.Client`:
/// - On success, `out_req` owns the active `std.http.Client.Request` (and `response.request == out_req`);
///   the caller is responsible for calling `out_req.deinit()`.
/// - On error, `out_req` has already been cleaned up with its connection marked closing so broken
///   sockets are never returned to `client.connection_pool`.
/// - If an idle pooled socket is available and fails pre-response with a stale-connection error,
///   evicts any older idle sockets for the same target and retries once on a fresh connection.
///   Fresh connections are never retried.
///
/// For other client types (e.g. `testing.MockHttpClient`), forwards directly to
/// `client.request` + send + `receiveHead`.
pub fn sendAndReceiveHead(
    client: anytype,
    method: http.Method,
    uri: std.Uri,
    out_req: anytype,
    opts: SendOptions,
) !@TypeOf(client.*).Response {
    if (@TypeOf(client) == *http.Client) {
        return sendAndReceiveHeadStd(client, method, uri, out_req, opts);
    }

    out_req.* = client.request(method, uri, opts.request_options) catch |err|
        return failAt(opts.failed_stage, .connect, err);
    errdefer abortRequest(out_req);

    if (opts.payload) |body| {
        out_req.transfer_encoding = .{ .content_length = body.len };
        out_req.sendBodyComplete(body) catch |err|
            return failAt(opts.failed_stage, .send, err);
    } else if (@hasDecl(@TypeOf(out_req.*), "sendBodiless")) {
        out_req.sendBodiless() catch |err|
            return failAt(opts.failed_stage, .send, err);
    }

    return out_req.receiveHead(opts.redirect_buffer) catch |err|
        return failAt(opts.failed_stage, .receive_head, err);
}

fn sendAndReceiveHeadStd(
    client: *http.Client,
    method: http.Method,
    uri: std.Uri,
    out_req: *http.Client.Request,
    opts: SendOptions,
) SendAndReceiveHeadError!http.Client.Response {
    if (opts.request_options.connection == null) {
        const pooled = acquirePooledConnection(client, uri) catch |err|
            return failAt(opts.failed_stage, .connect, err);
        if (pooled) |conn| {
            var is_stale = false;
            if (sendOnce(client, method, uri, out_req, conn, opts, &is_stale)) |resp| {
                return resp;
            } else |err| {
                if (!is_stale) return err;
                try client.io.checkCancel();
                evictIdleConnections(client, uri);
            }
        }
    }

    return sendOnce(client, method, uri, out_req, opts.request_options.connection, opts, null);
}

fn toStdFetchOptions(options: anytype) http.Client.FetchOptions {
    const T = @TypeOf(options);
    if (T == http.Client.FetchOptions) return options;
    const LocType = @TypeOf(options.location);
    var out: http.Client.FetchOptions = .{
        .location = if (LocType == http.Client.FetchOptions.Location)
            options.location
        else if (@hasField(LocType, "uri"))
            .{ .uri = options.location.uri }
        else
            .{ .url = options.location.url },
    };
    inline for (@typeInfo(T).@"struct".field_names) |field_name| {
        if (!comptime std.mem.eql(u8, field_name, "location")) {
            @field(out, field_name) = @field(options, field_name);
        }
    }
    return out;
}

/// Drop-in replacement for `std.http.Client.fetch` that transparently recovers from stale
/// pooled HTTP/1.1 keep-alive connections via `sendAndReceiveHead`.
///
/// For non-`*std.http.Client` types (e.g. `testing.MockHttpClient`), forwards directly to
/// `client.fetch(options)`.
pub fn fetch(client: anytype, options: anytype) !http.Client.FetchResult {
    if (@TypeOf(client) == *http.Client) {
        return fetchStd(client, toStdFetchOptions(options));
    }
    const res = try client.fetch(options);
    return .{ .status = res.status };
}

fn fetchStd(client: *http.Client, options: http.Client.FetchOptions) http.Client.FetchError!http.Client.FetchResult {
    const uri = switch (options.location) {
        .url => |u| try std.Uri.parse(u),
        .uri => |u| u,
    };
    const method: http.Method = options.method orelse
        if (options.payload != null) .POST else .GET;

    const redirect_behavior: http.Client.Request.RedirectBehavior = options.redirect_behavior orelse
        if (options.payload == null) @fromBackingInt(@intCast(3)) else .unhandled;

    const redirect_buffer: []u8 = if (redirect_behavior == .unhandled) &.{} else options.redirect_buffer orelse
        try client.allocator.alloc(u8, 8 * 1024);
    defer if (redirect_behavior != .unhandled and options.redirect_buffer == null) client.allocator.free(redirect_buffer);

    var req: http.Client.Request = undefined;
    var response = try sendAndReceiveHead(client, method, uri, &req, .{
        .request_options = .{
            .redirect_behavior = redirect_behavior,
            .headers = options.headers,
            .extra_headers = options.extra_headers,
            .privileged_headers = options.privileged_headers,
            .keep_alive = options.keep_alive,
        },
        .payload = options.payload,
        .redirect_buffer = redirect_buffer,
    });
    defer req.deinit();

    const response_writer = options.response_writer orelse {
        if (method != .HEAD) {
            const reader = response.reader(&.{});
            _ = reader.discardRemaining() catch |err| switch (err) {
                error.ReadFailed => return response.bodyErr().?,
            };
        }
        return .{ .status = response.head.status };
    };

    const decompress_buffer: []u8 = switch (response.head.content_encoding) {
        .identity => &.{},
        .zstd => options.decompress_buffer orelse try client.allocator.alloc(u8, std.compress.zstd.default_window_len),
        .deflate, .gzip => options.decompress_buffer orelse try client.allocator.alloc(u8, std.compress.flate.max_window_len),
        .compress => return error.UnsupportedCompressionMethod,
    };
    defer if (options.decompress_buffer == null and decompress_buffer.len > 0) client.allocator.free(decompress_buffer);

    var transfer_buffer: [64]u8 = undefined;
    var decompress: http.Decompress = undefined;
    const reader = response.readerDecompressing(&transfer_buffer, &decompress, decompress_buffer);

    _ = reader.streamRemaining(response_writer) catch |err| switch (err) {
        error.ReadFailed => return response.bodyErr().?,
        else => |e| return e,
    };

    return .{ .status = response.head.status };
}

// --- Tests ---

const TestServer = struct {
    const Mode = enum {
        close_after_first_response,
        close_immediately_without_response,
        barrier_two_then_close,
        redirect_to_drop,
    };

    io: Io,
    net_server: Io.net.Server,
    mode: Mode,
    mutex: Io.Mutex = .init,
    accepted_connections: usize = 0,
    handled_requests: usize = 0,
    redirect_requests: usize = 0,
    barrier_arrived: usize = 0,
    barrier_event: Io.Event = .unset,
    group: Io.Group = .init,

    fn start(allocator: std.mem.Allocator, io: Io, mode: Mode) !*TestServer {
        const addr = try Io.net.IpAddress.parseIp4("127.0.0.1", 0);
        const net_server = try addr.listen(io, .{ .reuse_address = true });
        const self = try allocator.create(TestServer);
        self.* = .{
            .io = io,
            .net_server = net_server,
            .mode = mode,
        };
        try self.group.concurrent(io, acceptLoop, .{self});
        return self;
    }

    fn stop(self: *TestServer, allocator: std.mem.Allocator) void {
        self.barrier_event.set(self.io);
        self.group.cancel(self.io);
        self.net_server.deinit(self.io);
        allocator.destroy(self);
    }

    fn urlAlloc(self: *const TestServer, allocator: std.mem.Allocator) ![]u8 {
        const port = self.net_server.socket.address.getPort();
        return std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/test", .{port});
    }

    fn acceptLoop(self: *TestServer) Io.Cancelable!void {
        while (true) {
            const stream = self.net_server.accept(self.io) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                return;
            };
            self.mutex.lockUncancelable(self.io);
            self.accepted_connections += 1;
            self.mutex.unlock(self.io);

            self.group.concurrent(self.io, handleConn, .{ self, stream }) catch {
                stream.close(self.io);
            };
        }
    }

    fn handleConn(self: *TestServer, stream: Io.net.Stream) Io.Cancelable!void {
        defer stream.close(self.io);

        var read_buf: [4096]u8 = undefined;
        var write_buf: [4096]u8 = undefined;
        var sr = stream.reader(self.io, &read_buf);
        var sw = stream.writer(self.io, &write_buf);
        var http_server = http.Server.init(&sr.interface, &sw.interface);

        if (self.mode == .redirect_to_drop) {
            while (true) {
                var request = http_server.receiveHead() catch return;
                const target = request.head.target;
                if (std.mem.eql(u8, target, "/seed")) {
                    request.respond("seeded", .{ .status = .ok, .keep_alive = true }) catch return;
                } else if (std.mem.eql(u8, target, "/redirect")) {
                    self.mutex.lockUncancelable(self.io);
                    self.redirect_requests += 1;
                    self.mutex.unlock(self.io);
                    request.respond("", .{
                        .status = .found,
                        .keep_alive = true,
                        .extra_headers = &.{.{ .name = "location", .value = "/drop" }},
                    }) catch return;
                } else {
                    // Drop the redirected request without sending response headers.
                    return;
                }
            }
        }

        var request = http_server.receiveHead() catch return;

        // Drain request body if present so closing produces a clean TCP FIN (not RST).
        // Skip for bodiless requests (e.g. GET), where `readerExpectNone` returns the read-only `.ending` reader.
        if (request.head.content_length != null or request.head.transfer_encoding != .none) {
            var body_buf: [1024]u8 = undefined;
            const body_reader = request.readerExpectNone(&body_buf);
            _ = body_reader.discardRemaining() catch return;
        }

        if (self.mode == .close_immediately_without_response) {
            return;
        }

        if (self.mode == .barrier_two_then_close) {
            self.mutex.lockUncancelable(self.io);
            self.barrier_arrived += 1;
            const arrived = self.barrier_arrived;
            self.mutex.unlock(self.io);
            if (arrived == 2) {
                self.barrier_event.set(self.io);
            } else if (arrived < 2) {
                self.barrier_event.wait(self.io) catch return error.Canceled;
            }
        }

        self.mutex.lockUncancelable(self.io);
        self.handled_requests += 1;
        const req_num = self.handled_requests;
        self.mutex.unlock(self.io);

        var resp_buf: [64]u8 = undefined;
        const body = std.fmt.bufPrint(&resp_buf, "ok-{d}", .{req_num}) catch "ok";
        // Respond with HTTP/1.1 keep-alive (no `Connection: close`), then return to close
        // the TCP socket server-side — simulating uvicorn's idle keep-alive timeout.
        request.respond(body, .{ .status = .ok, .keep_alive = true }) catch return;
    }
};

test "common.http.sendAndReceiveHead retries stale pooled keep-alive socket once" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const srv = try TestServer.start(allocator, io, .close_after_first_response);
    defer srv.stop(allocator);

    const url = try srv.urlAlloc(allocator);
    defer allocator.free(url);
    const uri = try std.Uri.parse(url);

    var client: http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    // First request succeeds and places its keep-alive socket into `connection_pool.free`.
    {
        var req: http.Client.Request = undefined;
        var resp = try sendAndReceiveHead(&client, .POST, uri, &req, .{ .payload = "{}" });
        defer req.deinit();
        try std.testing.expectEqual(http.Status.ok, resp.head.status);
        var buf: [64]u8 = undefined;
        var out: Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        _ = try resp.reader(&buf).streamRemaining(&out.writer);
        try std.testing.expectEqualStrings("ok-1", out.written());
    }
    try std.testing.expectEqual(@as(usize, 1), client.connection_pool.free_len);

    // Give the server fiber a moment to close the socket after sending response 1.
    try io.sleep(.fromMilliseconds(20), .awake);

    // Second request pulls the stale socket, detects EOF/reset, and retries on a fresh socket.
    {
        var req: http.Client.Request = undefined;
        var resp = try sendAndReceiveHead(&client, .POST, uri, &req, .{ .payload = "{}" });
        defer req.deinit();
        try std.testing.expectEqual(http.Status.ok, resp.head.status);
        var buf: [64]u8 = undefined;
        var out: Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        _ = try resp.reader(&buf).streamRemaining(&out.writer);
        try std.testing.expectEqualStrings("ok-2", out.written());
    }

    try std.testing.expectEqual(@as(usize, 2), srv.handled_requests);
    try std.testing.expectEqual(@as(usize, 2), srv.accepted_connections);
}

test "common.http.sendAndReceiveHead evicts multiple stale pooled sockets after concurrent calls" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const srv = try TestServer.start(allocator, io, .barrier_two_then_close);
    defer srv.stop(allocator);

    const url = try srv.urlAlloc(allocator);
    defer allocator.free(url);
    const uri = try std.Uri.parse(url);

    var client: http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    const Worker = struct {
        fn run(c: *http.Client, u: std.Uri, alloc: std.mem.Allocator) !void {
            var req: http.Client.Request = undefined;
            var resp = try sendAndReceiveHead(c, .POST, u, &req, .{ .payload = "{}" });
            defer req.deinit();
            var buf: [64]u8 = undefined;
            var out: Io.Writer.Allocating = .init(alloc);
            defer out.deinit();
            _ = try resp.reader(&buf).streamRemaining(&out.writer);
        }
    };

    // Two concurrent requests open two sockets; both complete and return to `pool.free`.
    var f1 = try io.concurrent(Worker.run, .{ &client, uri, allocator });
    var f2 = try io.concurrent(Worker.run, .{ &client, uri, allocator });
    try f1.await(io);
    try f2.await(io);

    try std.testing.expectEqual(@as(usize, 2), client.connection_pool.free_len);

    // Wait for server to close both idle sockets.
    try io.sleep(.fromMilliseconds(20), .awake);

    // Third request pops stale socket #2, evicts stale socket #1, and succeeds on fresh socket #3.
    {
        var req: http.Client.Request = undefined;
        var resp = try sendAndReceiveHead(&client, .POST, uri, &req, .{ .payload = "{}" });
        defer req.deinit();
        try std.testing.expectEqual(http.Status.ok, resp.head.status);
        var buf: [64]u8 = undefined;
        var out: Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        _ = try resp.reader(&buf).streamRemaining(&out.writer);
        try std.testing.expectEqualStrings("ok-3", out.written());
    }

    try std.testing.expectEqual(@as(usize, 3), srv.handled_requests);
    try std.testing.expectEqual(@as(usize, 3), srv.accepted_connections);
}

test "common.http.sendAndReceiveHead does not retry a fresh connection that closes without headers" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const srv = try TestServer.start(allocator, io, .close_immediately_without_response);
    defer srv.stop(allocator);

    const url = try srv.urlAlloc(allocator);
    defer allocator.free(url);
    const uri = try std.Uri.parse(url);

    var client: http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var req: http.Client.Request = undefined;
    var stage: Stage = .connect;
    const err_res = sendAndReceiveHead(&client, .POST, uri, &req, .{
        .payload = "{\"call\":\"non_idempotent\"}",
        .failed_stage = &stage,
    });
    try std.testing.expectError(error.HttpConnectionClosing, err_res);
    try std.testing.expectEqual(Stage.receive_head, stage);

    // Must not have retried (only 1 TCP connection) and must not have pooled the dead socket.
    try std.testing.expectEqual(@as(usize, 1), srv.accepted_connections);
    try std.testing.expectEqual(@as(usize, 0), client.connection_pool.free_len);
}

test "common.http.fetch recovers from stale pooled keep-alive sockets for GET and POST" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const srv = try TestServer.start(allocator, io, .close_after_first_response);
    defer srv.stop(allocator);

    const url = try srv.urlAlloc(allocator);
    defer allocator.free(url);
    const uri = try std.Uri.parse(url);

    var client: http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    // 1. GET pools a socket
    {
        var out: Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        const res = try fetch(&client, .{
            .location = .{ .uri = uri },
            .response_writer = &out.writer,
        });
        try std.testing.expectEqual(http.Status.ok, res.status);
        try std.testing.expectEqualStrings("ok-1", out.written());
    }

    try io.sleep(.fromMilliseconds(20), .awake);

    // 2. POST reuses stale socket -> recovers transparently
    {
        var out: Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        const res = try fetch(&client, .{
            .location = .{ .uri = uri },
            .method = .POST,
            .payload = "{\"hello\":true}",
            .response_writer = &out.writer,
        });
        try std.testing.expectEqual(http.Status.ok, res.status);
        try std.testing.expectEqualStrings("ok-2", out.written());
    }

    try io.sleep(.fromMilliseconds(20), .awake);

    // 3. GET reuses stale socket -> recovers transparently
    {
        var out: Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        const res = try fetch(&client, .{
            .location = .{ .uri = uri },
            .response_writer = &out.writer,
        });
        try std.testing.expectEqual(http.Status.ok, res.status);
        try std.testing.expectEqualStrings("ok-3", out.written());
    }
}

test "common.http.fetch does not replay original request when redirect target closes" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const srv = try TestServer.start(allocator, io, .redirect_to_drop);
    defer srv.stop(allocator);

    const port = srv.net_server.socket.address.getPort();
    const seed_url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/seed", .{port});
    defer allocator.free(seed_url);
    const redirect_url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/redirect", .{port});
    defer allocator.free(redirect_url);

    var client: http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    // 1. Seed a healthy keep-alive socket in `connection_pool.free`.
    {
        var out: Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        const res = try fetch(&client, .{
            .location = .{ .url = seed_url },
            .response_writer = &out.writer,
        });
        try std.testing.expectEqual(http.Status.ok, res.status);
        try std.testing.expectEqualStrings("seeded", out.written());
    }
    try std.testing.expectEqual(@as(usize, 1), client.connection_pool.free_len);

    // 2. Request `/redirect` on the pooled socket; server replies 302 -> `/drop` on the same
    //    host (reusing the same connection pointer) and then closes `/drop` without headers.
    //    Must NOT mark the original pooled request stale or replay `/redirect`.
    var out: Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try std.testing.expectError(error.HttpConnectionClosing, fetch(&client, .{
        .location = .{ .url = redirect_url },
        .response_writer = &out.writer,
    }));
    try std.testing.expectEqual(@as(usize, 1), srv.redirect_requests);
}
