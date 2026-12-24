//! Takes a `*std.Io.Writer` and supports writing objects to that stream via the JSON-RPC format.
//!
//! Writing to the provided `Io.Writer` is mediated by a mutex and is threadsafe.

const std = @import("std");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;

const JsonRpcWriter = @This();

writer: *Io.Writer,
write_buffer: std.Io.Writer.Allocating,
write_mutex: Io.Mutex,

/// Options for writing JSON-RPC messages.
pub const Options = struct {
    /// Whether to prefix the message with a "Content-Length" header.
    ///
    /// Defaults to `false`.
    use_headers: bool = false,
};

/// Initializes a new `JsonRpcWriter`.
///
/// The returned `JsonRpcWriter` must be deinitialized when no longer needed by calling `deinit()`.
pub fn init(allocator: Allocator, writer: *Io.Writer) JsonRpcWriter {
    return .{
        .writer = writer,
        .write_buffer = .init(allocator),
        .write_mutex = .init,
    };
}

/// Frees the resources associated with the `JsonRpcWriter`.
///
/// It is not safe to call this function if the `JsonRpcWriter` is still in use by another thread.
pub fn deinit(self: *JsonRpcWriter) void {
    self.write_buffer.deinit();
}

/// Writes a JSON-RPC raw message (payload) directly to the stream.
///
/// Acquires an exclusive lock on the writer and writes the payload to the stream.
pub fn writeRawMessage(self: *JsonRpcWriter, io: Io, payload: []const u8, options: Options) !void {
    try self.write_mutex.lock(io);
    defer self.write_mutex.unlock(io);

    try self.writeInternal(payload, options);
}

/// Serializes the given value to JSON and writes it to the stream.
///
/// Acquires an exclusive lock on the writer and writes the JSON-serialized value to the stream.
pub fn writeJsonObject(self: *JsonRpcWriter, io: Io, value: anytype, options: Options) !void {
    try self.write_mutex.lock(io);
    defer self.write_mutex.unlock(io);

    self.write_buffer.clearRetainingCapacity();
    var stringifier = std.json.Stringify{
        .writer = &self.write_buffer.writer,
        .options = .{},
    };
    try stringifier.write(value);

    try self.writeInternal(self.write_buffer.written(), options);
}

/// Writes a JSON-RPC 2.0 request envelope to the stream.
pub fn writeRequest(
    self: *JsonRpcWriter,
    io: Io,
    id: types.RequestId,
    method: anytype,
    params: anytype,
    options: Options,
) !void {
    try self.writeJsonObject(io, types.Request(@TypeOf(method), @TypeOf(params)){
        .id = id,
        .method = method,
        .params = params,
    }, options);
}

/// Writes a JSON-RPC 2.0 notification envelope to the stream.
pub fn writeNotification(
    self: *JsonRpcWriter,
    io: Io,
    method: anytype,
    params: anytype,
    options: Options,
) !void {
    try self.writeJsonObject(io, types.Notification(@TypeOf(method), @TypeOf(params)){
        .method = method,
        .params = params,
    }, options);
}

/// Writes a JSON-RPC 2.0 success response envelope to the stream.
pub fn writeResult(
    self: *JsonRpcWriter,
    io: Io,
    id: types.RequestId,
    result: anytype,
    options: Options,
) !void {
    try self.writeJsonObject(io, types.ResultResponse(@TypeOf(result)){
        .id = id,
        .result = result,
    }, options);
}

/// Writes a JSON-RPC 2.0 error response envelope to the stream.
pub fn writeError(
    self: *JsonRpcWriter,
    io: Io,
    id: types.RequestId,
    err: types.Error,
    options: Options,
) !void {
    try self.writeJsonObject(io, types.ErrorResponse{
        .id = id,
        .@"error" = err,
    }, options);
}

/// Internal method that handles writing the payload to the stream. It assumes the caller has
/// already acquired the `write_mutex`.
fn writeInternal(self: *JsonRpcWriter, payload: []const u8, options: Options) !void {
    if (options.use_headers) {
        var header_buf: [64]u8 = undefined;
        const header = try std.fmt.bufPrint(&header_buf, "Content-Length: {d}\r\n\r\n", .{payload.len});
        try self.writer.writeAll(header);
        try self.writer.writeAll(payload);
    } else {
        try self.writer.writeAll(payload);
        try self.writer.writeAll("\n");
    }
    try self.writer.flush();
}

test writeJsonObject {
    const TestObject = struct {
        jsonrpc: []const u8,
        method: []const u8,
        id: u64,
    };

    const allocator = std.testing.allocator;

    // Test writing with headers
    {
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var writer = JsonRpcWriter.init(allocator, &buffer.writer);
        defer writer.deinit();

        const msg = TestObject{
            .jsonrpc = "2.0",
            .method = "initialize",
            .id = 1,
        };

        try writer.writeJsonObject(std.testing.io, msg, .{ .use_headers = true });

        const expected = "Content-Length: 46\r\n\r\n{\"jsonrpc\":\"2.0\",\"method\":\"initialize\",\"id\":1}";
        try std.testing.expectEqualStrings(expected, buffer.written());
    }

    // Test writing without headers
    {
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var writer = JsonRpcWriter.init(allocator, &buffer.writer);
        defer writer.deinit();

        const msg = TestObject{
            .jsonrpc = "2.0",
            .method = "initialize",
            .id = 2,
        };

        try writer.writeJsonObject(std.testing.io, msg, .{ .use_headers = false });

        const expected = "{\"jsonrpc\":\"2.0\",\"method\":\"initialize\",\"id\":2}\n";
        try std.testing.expectEqualStrings(expected, buffer.written());
    }
}

test writeRawMessage {
    const allocator = std.testing.allocator;

    // Test writing raw message with headers
    {
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var writer = JsonRpcWriter.init(allocator, &buffer.writer);
        defer writer.deinit();

        const payload = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}";
        try writer.writeRawMessage(std.testing.io, payload, .{ .use_headers = true });

        const expected = "Content-Length: 46\r\n\r\n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}";
        try std.testing.expectEqualStrings(expected, buffer.written());
    }

    // Test writing raw message without headers
    {
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var writer = JsonRpcWriter.init(allocator, &buffer.writer);
        defer writer.deinit();

        const payload = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"initialize\"}";
        try writer.writeRawMessage(std.testing.io, payload, .{ .use_headers = false });

        const expected = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"initialize\"}\n";
        try std.testing.expectEqualStrings(expected, buffer.written());
    }
}

test "writeJsonObject - consecutive calls with headers" {
    const TestObject = struct {
        jsonrpc: []const u8,
        method: []const u8,
        id: u64,
    };

    const allocator = std.testing.allocator;

    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var writer = JsonRpcWriter.init(allocator, &buffer.writer);
    defer writer.deinit();

    const msg1 = TestObject{
        .jsonrpc = "2.0",
        .method = "initialize",
        .id = 1,
    };
    try writer.writeJsonObject(std.testing.io, msg1, .{ .use_headers = true });

    const msg2 = TestObject{
        .jsonrpc = "2.0",
        .method = "initialized",
        .id = 2,
    };
    try writer.writeJsonObject(std.testing.io, msg2, .{ .use_headers = true });

    const expected =
        "Content-Length: 46\r\n\r\n{\"jsonrpc\":\"2.0\",\"method\":\"initialize\",\"id\":1}" ++
        "Content-Length: 47\r\n\r\n{\"jsonrpc\":\"2.0\",\"method\":\"initialized\",\"id\":2}";
    try std.testing.expectEqualStrings(expected, buffer.written());
}

test "writeRawMessage - handles short writes" {
    const allocator = std.testing.allocator;

    const ShortSink = struct {
        out: std.ArrayList(u8) = .empty,
        allocator: Allocator,
        interface: Io.Writer,
        drain_calls: usize = 0,

        fn init(alloc: Allocator, writer_buf: []u8) @This() {
            return .{
                .allocator = alloc,
                .interface = .{
                    .vtable = &.{
                        .drain = drain,
                    },
                    .buffer = writer_buf,
                },
            };
        }

        fn deinit(self: *@This()) void {
            self.out.deinit(self.allocator);
        }

        fn drain(w: *Io.Writer, data: []const []const u8, splat: usize) Io.Writer.Error!usize {
            const self: *@This() = @fieldParentPtr("interface", w);
            self.drain_calls += 1;
            if (w.end > 0) {
                self.out.appendSlice(self.allocator, w.buffer[0..w.end]) catch return error.WriteFailed;
                w.end = 0;
            }
            const max_chunk: usize = 3;
            for (data[0 .. data.len - 1]) |slice| {
                if (slice.len == 0) continue;
                const n = @min(slice.len, max_chunk);
                self.out.appendSlice(self.allocator, slice[0..n]) catch return error.WriteFailed;
                return n;
            }
            const last = data[data.len - 1];
            if (splat > 0 and last.len > 0) {
                const n = @min(last.len, max_chunk);
                self.out.appendSlice(self.allocator, last[0..n]) catch return error.WriteFailed;
                return n;
            }
            return 0;
        }
    };

    const payload = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}";

    // Without headers
    {
        var writer_buf: [4]u8 = undefined;
        var sink = ShortSink.init(allocator, &writer_buf);
        defer sink.deinit();

        var writer = JsonRpcWriter.init(allocator, &sink.interface);
        defer writer.deinit();

        try writer.writeRawMessage(std.testing.io, payload, .{ .use_headers = false });
        try std.testing.expect(sink.drain_calls > 1);
        try std.testing.expectEqualStrings(payload ++ "\n", sink.out.items);
    }

    // With headers
    {
        var writer_buf: [4]u8 = undefined;
        var sink = ShortSink.init(allocator, &writer_buf);
        defer sink.deinit();

        var writer = JsonRpcWriter.init(allocator, &sink.interface);
        defer writer.deinit();

        try writer.writeRawMessage(std.testing.io, payload, .{ .use_headers = true });
        try std.testing.expect(sink.drain_calls > 1);
        try std.testing.expectEqualStrings("Content-Length: 46\r\n\r\n" ++ payload, sink.out.items);
    }
}

test "typed writeRequest, writeNotification, writeResult, and writeError" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var writer = JsonRpcWriter.init(allocator, &buffer.writer);
    defer writer.deinit();

    const PingParams = struct { seq: i64 };
    try writer.writeRequest(io, .{ .integer = 1 }, @as([]const u8, "ping"), PingParams{ .seq = 7 }, .{});
    try writer.writeNotification(io, @as([]const u8, "notifications/initialized"), @as(?struct {}, null), .{});
    try writer.writeResult(io, .{ .string = "req-2" }, struct { ok: bool }{ .ok = true }, .{});
    try writer.writeError(io, .null, .{ .code = types.ErrorCode.parse_error, .message = "Parse error" }, .{ .use_headers = true });

    const expected =
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\",\"params\":{\"seq\":7}}\n" ++
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n" ++
        "{\"jsonrpc\":\"2.0\",\"id\":\"req-2\",\"result\":{\"ok\":true}}\n" ++
        "Content-Length: 75\r\n\r\n{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32700,\"message\":\"Parse error\"}}";
    try std.testing.expectEqualStrings(expected, buffer.written());
}
