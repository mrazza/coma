const std = @import("std");
const common = @import("common");
const testing = @import("testing");
const llm = @import("llm");

const Allocator = std.mem.Allocator;

pub const JsonHttpClient = MakeJsonClient(std.http.Client);
pub const MockJsonClient = MakeJsonClient(testing.MockHttpClient);

/// Generates a JSON HTTP client wrapper parameterized by the underlying HTTP client type.
///
/// The resulting type is as thread-safe as the underlying client type. Therefore, for JsonClients
/// created against `std.http.Client` individual connects and requests are created in a thread-safe
/// manner but each request, itself, is not thread-safe.
pub fn MakeJsonClient(comptime ClientType: type) type {
    return struct {
        http_client: *ClientType,

        const Self = @This();

        pub const StreamingResponse = struct {
            request: ClientType.Request,
            response: ClientType.Response,
            transfer_buffer: [1024]u8 = undefined,

            pub fn deinit(self: *StreamingResponse) void {
                self.request.deinit();
            }

            pub fn reader(self: *StreamingResponse) *std.Io.Reader {
                if (@hasField(ClientType.Response, "request")) {
                    self.response.request = &self.request;
                }
                return self.response.reader(&self.transfer_buffer);
            }
        };

        /// Sends an HTTP GET request to the specified URI and parses the JSON response into `arena`.
        ///
        /// Transient HTTP buffering uses `scratch` and is freed before returning.
        /// All retained allocations in the returned `ResponseType` live in `arena`.
        pub fn getRequest(self: *Self, scratch: Allocator, arena: Allocator, comptime ResponseType: type, uri: std.Uri) !ResponseType {
            var response_buffer = std.Io.Writer.Allocating.init(scratch);
            defer response_buffer.deinit();

            const result = try common.http.fetch(self.http_client, .{
                .location = .{ .uri = uri },
                .response_writer = &response_buffer.writer,
            });

            if (result.status.class() == .success) {
                return try std.json.parseFromSliceLeaky(
                    ResponseType,
                    arena,
                    response_buffer.written(),
                    .{ .ignore_unknown_fields = true, .allocate = std.json.AllocWhen.alloc_always },
                );
            } else {
                return error.HttpRequestFailed;
            }
        }

        /// Sends an HTTP POST request to the specified URI with a JSON-serialized payload
        /// and parses the JSON response into `arena`.
        ///
        /// Transient serialization and HTTP buffering use `scratch` and are freed before returning.
        /// All retained allocations in the returned `ResponseType` live in `arena`.
        pub fn postRequest(
            self: *Self,
            scratch: Allocator,
            arena: Allocator,
            comptime RequestType: type,
            comptime ResponseType: type,
            uri: std.Uri,
            request: RequestType,
        ) !ResponseType {
            const payload = try common.json.stringifyAlloc(scratch, request, .{ .emit_null_optional_fields = false });
            defer scratch.free(payload);
            var response_buffer: std.Io.Writer.Allocating = .init(scratch);
            defer response_buffer.deinit();

            const result = try common.http.fetch(self.http_client, .{
                .location = .{ .uri = uri },
                .response_writer = &response_buffer.writer,
                .method = std.http.Method.POST,
                .payload = payload,
            });

            if (result.status.class() == .success) {
                return try std.json.parseFromSliceLeaky(
                    ResponseType,
                    arena,
                    response_buffer.written(),
                    .{ .ignore_unknown_fields = true, .allocate = std.json.AllocWhen.alloc_always },
                );
            } else {
                std.log.warn("HTTP Call Failed: {any}\n{s}\n", .{ result.status, response_buffer.written() });
                return error.HttpRequestFailed;
            }
        }

        /// Sends an HTTP POST request to the specified URI with a JSON-serialized payload
        /// and returns a StreamingResponseReader to incrementally read the response.
        ///
        /// Note, given the incrementality the response is streamed raw and the caller must JSON
        /// deserialize it.
        pub fn postRequestStreaming(
            self: *Self,
            allocator: Allocator,
            comptime RequestType: type,
            uri: std.Uri,
            request: RequestType,
        ) !StreamingResponse {
            const payload = try common.json.stringifyAlloc(allocator, request, .{});
            defer allocator.free(payload);

            var redirect_buffer: [8000]u8 = undefined;
            var req: ClientType.Request = undefined;
            const response = try common.http.sendAndReceiveHead(self.http_client, .POST, uri, &req, .{
                .request_options = .{
                    .headers = .{
                        .content_type = .{ .override = "application/json" },
                        .accept_encoding = .{ .override = "identity" },
                    },
                },
                .payload = payload,
                .redirect_buffer = &redirect_buffer,
            });
            errdefer common.http.abortRequest(&req);

            if (response.head.status.class() != .success) {
                return error.HttpRequestFailed;
            }

            return .{
                .request = req,
                .response = response,
            };
        }
    };
}

test "getRequest success" {
    const allocator = std.testing.allocator;
    const uri = try std.Uri.parse("https://example.com/test");

    const Response = struct {
        model: []const u8,
        nextPageToken: ?[]const u8,
    };

    var mock_client: testing.MockHttpClient = .{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "example.com",
                .expected_path = "/test",
                .expected_method = .GET,
                .expected_payload = null,
                .response_status = .ok,
                .response_body = "{\"model\": \"model\", \"nextPageToken\": null}",
            },
        },
    };

    var rpc_client: MockJsonClient = .{ .http_client = &mock_client };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const result = try rpc_client.getRequest(allocator, arena.allocator(), Response, uri);

    try std.testing.expectEqualStrings("model", result.model);
    try std.testing.expectEqual(null, result.nextPageToken);
}

test "getRequest failure" {
    const allocator = std.testing.allocator;
    const uri = try std.Uri.parse("https://example.com/test");

    const Response = struct {
        model: []const u8,
        nextPageToken: []const u8,
    };

    var mock_client: testing.MockHttpClient = .{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "example.com",
                .expected_path = "/test",
                .expected_method = .GET,
                .expected_payload = null,
                .response_status = .not_found,
                .response_body = "",
            },
        },
    };

    var rpc_client: MockJsonClient = .{ .http_client = &mock_client };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    try std.testing.expectError(error.HttpRequestFailed, rpc_client.getRequest(allocator, arena.allocator(), Response, uri));
}

test "postRequest success" {
    const allocator = std.testing.allocator;
    const uri = try std.Uri.parse("https://example.com/post");

    const RequestPayload = struct {
        input: []const u8,
    };

    const Response = struct {
        id: []const u8,
    };

    var mock_client: testing.MockHttpClient = .{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "example.com",
                .expected_path = "/post",
                .expected_method = .POST,
                .expected_payload = "{\"input\":\"hello\"}",
                .response_status = .ok,
                .response_body = "{\"id\":\"123\"}",
            },
        },
    };

    var rpc_client: MockJsonClient = .{ .http_client = &mock_client };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const request = RequestPayload{ .input = "hello" };

    const result = try rpc_client.postRequest(allocator, arena.allocator(), RequestPayload, Response, uri, request);

    try std.testing.expectEqualStrings("123", result.id);
}

test "postRequest failure" {
    const allocator = std.testing.allocator;
    const uri = try std.Uri.parse("https://example.com/post");

    const RequestPayload = struct {
        input: []const u8,
    };

    const Response = struct {
        id: []const u8,
    };

    var mock_client: testing.MockHttpClient = .{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "example.com",
                .expected_path = "/post",
                .expected_method = .POST,
                .expected_payload = "{\"input\":\"hello\"}",
                .response_status = .internal_server_error,
                .response_body = "",
            },
        },
    };

    var rpc_client: MockJsonClient = .{ .http_client = &mock_client };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const request = RequestPayload{ .input = "hello" };

    try std.testing.expectError(error.HttpRequestFailed, rpc_client.postRequest(allocator, arena.allocator(), RequestPayload, Response, uri, request));
}

test "postRequestStreaming success" {
    const allocator = std.testing.allocator;
    const uri = try std.Uri.parse("https://example.com/stream");

    const RequestPayload = struct {
        input: []const u8,
    };

    var mock_client: testing.MockHttpClient = .{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "example.com",
                .expected_path = "/stream",
                .expected_method = .POST,
                .expected_payload = "{\"input\":\"stream-test\"}",
                .response_status = .ok,
                .response_body = "chunk1\nchunk2\n",
            },
        },
    };

    var rpc_client: MockJsonClient = .{ .http_client = &mock_client };

    const request = RequestPayload{ .input = "stream-test" };

    var response_reader = try rpc_client.postRequestStreaming(allocator, RequestPayload, uri, request);
    defer response_reader.deinit();

    var buf: [100]u8 = undefined;
    const reader = response_reader.reader();
    const bytes_read = try reader.readSliceShort(&buf);
    try std.testing.expectEqualStrings("chunk1\nchunk2\n", buf[0..bytes_read]);
}

test "postRequestStreaming failure" {
    const allocator = std.testing.allocator;
    const uri = try std.Uri.parse("https://example.com/stream");

    const RequestPayload = struct {
        input: []const u8,
    };

    var mock_client: testing.MockHttpClient = .{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "example.com",
                .expected_path = "/stream",
                .expected_method = .POST,
                .expected_payload = "{\"input\":\"stream-test\"}",
                .response_status = .internal_server_error,
                .response_body = "",
            },
        },
    };

    var rpc_client: MockJsonClient = .{ .http_client = &mock_client };

    const request = RequestPayload{ .input = "stream-test" };

    try std.testing.expectError(error.HttpRequestFailed, rpc_client.postRequestStreaming(allocator, RequestPayload, uri, request));
}

test "JsonHttpClient recovers from stale keep-alive sockets across getRequest, postRequest, and postRequestStreaming" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const CloseOnceServer = struct {
        io: std.Io,
        net_server: std.Io.net.Server,
        group: std.Io.Group = .init,

        fn start(alloc: Allocator, io_ctx: std.Io) !*@This() {
            const addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
            const net_server = try addr.listen(io_ctx, .{ .reuse_address = true });
            const self = try alloc.create(@This());
            self.* = .{ .io = io_ctx, .net_server = net_server };
            try self.group.concurrent(io_ctx, acceptLoop, .{self});
            return self;
        }

        fn stop(self: *@This(), alloc: Allocator) void {
            self.net_server.deinit(self.io);
            self.group.cancel(self.io);
            alloc.destroy(self);
        }

        fn acceptLoop(self: *@This()) std.Io.Cancelable!void {
            while (true) {
                const stream = self.net_server.accept(self.io) catch |err| {
                    if (err == error.Canceled) return error.Canceled;
                    return;
                };
                self.group.concurrent(self.io, handleConn, .{ self, stream }) catch {
                    stream.close(self.io);
                };
            }
        }

        fn handleConn(self: *@This(), stream: std.Io.net.Stream) std.Io.Cancelable!void {
            defer stream.close(self.io);
            var read_buf: [4096]u8 = undefined;
            var write_buf: [4096]u8 = undefined;
            var sr = stream.reader(self.io, &read_buf);
            var sw = stream.writer(self.io, &write_buf);
            var srv = std.http.Server.init(&sr.interface, &sw.interface);

            var req = srv.receiveHead() catch return;
            if (req.head.content_length != null or req.head.transfer_encoding != .none) {
                var body_buf: [1024]u8 = undefined;
                _ = req.readerExpectNone(&body_buf).discardRemaining() catch return;
            }

            req.respond("{\"id\":\"ok\"}", .{
                .status = .ok,
                .keep_alive = true,
                .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }},
            }) catch return;
            // Return immediately to close the keep-alive socket server-side.
        }
    };

    const srv = try CloseOnceServer.start(allocator, io);
    defer srv.stop(allocator);

    const url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/api", .{srv.net_server.socket.address.getPort()});
    defer allocator.free(url);
    const uri = try std.Uri.parse(url);

    var http_client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer http_client.deinit();
    var rpc_client: JsonHttpClient = .{ .http_client = &http_client };

    const Req = struct { input: []const u8 };
    const Resp = struct { id: []const u8 };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    // 1. GET pools a socket; server closes it.
    const r1 = try rpc_client.getRequest(allocator, arena.allocator(), Resp, uri);
    try std.testing.expectEqualStrings("ok", r1.id);
    try io.sleep(.fromMilliseconds(20), .awake);

    // 2. POST hits stale socket, retries cleanly, pools a new socket; server closes it.
    const r2 = try rpc_client.postRequest(allocator, arena.allocator(), Req, Resp, uri, .{ .input = "a" });
    try std.testing.expectEqualStrings("ok", r2.id);
    try io.sleep(.fromMilliseconds(20), .awake);

    // 3. Streaming POST hits stale socket, retries cleanly, and streams response body.
    var stream_resp = try rpc_client.postRequestStreaming(allocator, Req, uri, .{ .input = "b" });
    defer stream_resp.deinit();
    var buf: [64]u8 = undefined;
    const n = try stream_resp.reader().readSliceShort(&buf);
    try std.testing.expectEqualStrings("{\"id\":\"ok\"}", buf[0..n]);
}
