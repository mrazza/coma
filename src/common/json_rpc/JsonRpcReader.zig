//! Takes a `*std.Io.Reader` that contains a [JSON-RPC](https://www.jsonrpc.org/specification) stream.
//!
//! Reads individual JSON-RPC messages from the stream and returns them as byte slices.
//! Supports both streams prefixed with `Content-Length` headers and streams without headers.
//!
//! This is NOT threadsafe.

const std = @import("std");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;

const JsonRpcReader = @This();

pub const Options = struct {
    /// Maximum allowed message size in bytes (both newline-delimited lines and `Content-Length` bodies).
    max_message_bytes: usize = 16 * 1024 * 1024,
    /// Maximum number of header lines permitted before the blank line separator.
    max_header_lines: usize = 64,
    /// Maximum cumulative header bytes permitted before the blank line separator.
    max_header_bytes: usize = 64 * 1024,
    /// Whether to recognize LSP-style `Content-Length:` header framing.
    /// Set to `false` for transports whose spec is strictly newline-delimited (e.g. MCP stdio).
    allow_headers: bool = true,
};

allocator: Allocator,
reader: *Io.Reader,
read_buffer: std.Io.Writer.Allocating,
options: Options,

/// Initializes a new `JsonRpcReader` with default options.
///
/// The returned `JsonRpcReader` must be deinitialized when no longer needed by calling `deinit()`.
pub fn init(allocator: Allocator, reader: *Io.Reader) JsonRpcReader {
    return initWithOptions(allocator, reader, .{});
}

/// Initializes a new `JsonRpcReader` with explicit framing/size options.
pub fn initWithOptions(allocator: Allocator, reader: *Io.Reader, options: Options) JsonRpcReader {
    return .{
        .allocator = allocator,
        .reader = reader,
        .read_buffer = .init(allocator),
        .options = options,
    };
}

/// Frees the resources associated with the `JsonRpcReader`.
pub fn deinit(self: *JsonRpcReader) void {
    self.read_buffer.deinit();
}

/// Reads the next raw JSON-RPC message from the stream and returns it as a raw byte slice
/// allocated with `self.allocator`.
///
/// The returned slice must be freed by the caller.
/// Note: returning `error.MessageTooLarge` leaves stream framing unaligned (the remainder of
/// the oversized line/headers/body is not drained); callers must abort or close the stream.
pub fn readRawMessage(self: *JsonRpcReader) ![]const u8 {
    return self.readRawMessageAlloc(self.allocator);
}

/// Reads the next raw JSON-RPC message from the stream and returns it as a raw byte slice
/// allocated with `allocator`.
///
/// The returned slice must be freed by the caller using `allocator`.
/// Note: returning `error.MessageTooLarge` leaves stream framing unaligned; callers must abort
/// or close the stream.
pub fn readRawMessageAlloc(self: *JsonRpcReader, allocator: Allocator) ![]u8 {
    return allocator.dupe(u8, try self.readRawMessageInternal());
}

/// Reads the next JSON-RPC message from the stream and parses it as `ObjectType`
/// into the caller-provided `arena`.
///
/// All allocations in the returned value live in `arena` and are released when
/// the caller frees or resets `arena`.
/// Note: returning `error.MessageTooLarge` leaves stream framing unaligned; callers must abort
/// or close the stream.
pub fn readJsonObject(self: *JsonRpcReader, arena: Allocator, ObjectType: type) !ObjectType {
    const raw = try self.readRawMessageInternal();
    return try std.json.parseFromSliceLeaky(ObjectType, arena, raw, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
}

/// Reads the next JSON-RPC message from the stream, parses its JSON syntax into `arena`,
/// validates the `"jsonrpc": "2.0"` envelope, and classifies it into an `IncomingMessage`.
///
/// Syntax errors return `std.json.ParseError`, while invalid envelopes return
/// `types.ParseMessageError` (`InvalidJsonRpcVersion` or `InvalidMessage`).
/// All slices and `std.json.Value` nodes in the returned `IncomingMessage` live in `arena`
/// and remain valid until the caller frees or resets `arena`.
/// Note: returning `error.MessageTooLarge` leaves stream framing unaligned; callers must abort
/// or close the stream.
pub fn readMessage(self: *JsonRpcReader, arena: Allocator) !types.IncomingMessage {
    const raw = try self.readRawMessageInternal();
    const json_val = try std.json.parseFromSliceLeaky(std.json.Value, arena, raw, .{ .allocate = .alloc_always });
    return try types.parseIncomingMessage(json_val);
}

fn streamLine(self: *JsonRpcReader) ![]const u8 {
    self.read_buffer.clearRetainingCapacity();
    // Allow up to max_message_bytes + 1 (for optional trailing '\r') plus 1 byte to detect delimiter.
    const limit: Io.Limit = .limited(self.options.max_message_bytes +| 2);
    _ = self.reader.streamDelimiterLimit(&self.read_buffer.writer, '\n', limit) catch |err| switch (err) {
        error.StreamTooLong => return error.MessageTooLarge,
        error.WriteFailed => return error.OutOfMemory,
        error.ReadFailed => return error.ReadFailed,
    };
    if (self.reader.seek < self.reader.end) {
        self.reader.toss(1);
    } else if (self.read_buffer.written().len == 0) {
        return error.EndOfStream;
    }
    var line = self.read_buffer.written();
    if (line.len > 0 and line[line.len - 1] == '\r') {
        line = line[0 .. line.len - 1];
    }
    if (line.len > self.options.max_message_bytes) return error.MessageTooLarge;
    return line;
}

fn readRawMessageInternal(self: *JsonRpcReader) ![]const u8 {
    const line = try self.streamLine();

    if (line.len == 0) return error.UnexpectedEndOfInput;

    // TODO: We assume that the first header (in LSP-style JSON-RPC) is "Content-Length".
    // This may not always be true. "Content-Type" is another common header and the
    // spec does not specify ordering.
    if (self.options.allow_headers and std.ascii.startsWithIgnoreCase(line, "Content-Length:")) {
        const parts = std.mem.trim(u8, line["Content-Length:".len..], " \t");
        const content_length = try std.fmt.parseInt(usize, parts, 10);
        if (content_length > self.options.max_message_bytes) return error.MessageTooLarge;

        var header_lines: usize = 1;
        var header_bytes: usize = line.len;
        if (header_bytes > self.options.max_header_bytes) return error.MessageTooLarge;

        // The protocol specifies that all headers are followed by a blank line.
        // Therefore, we consume all content until a blank line.
        while (true) {
            const expected_empty = try self.streamLine();
            if (expected_empty.len == 0) {
                break;
            }
            header_lines += 1;
            header_bytes +|= expected_empty.len;
            if (header_lines > self.options.max_header_lines or header_bytes > self.options.max_header_bytes) {
                return error.MessageTooLarge;
            }
        }

        self.read_buffer.clearRetainingCapacity();
        self.reader.streamExact(&self.read_buffer.writer, content_length) catch |err| switch (err) {
            error.WriteFailed => return error.OutOfMemory,
            error.ReadFailed => return error.ReadFailed,
            error.EndOfStream => return error.EndOfStream,
        };
        return self.read_buffer.written();
    } else {
        return line;
    }
}

test readJsonObject {
    const TestObjectParams = struct {
        version: []const u8,
    };

    const TestObject = struct {
        jsonrpc: []const u8,
        method: []const u8,
        params: TestObjectParams,
        id: u64,
    };

    // test reading newline delimited messages
    {
        const input =
            \\{"jsonrpc":"2.0","method":"initialize","params":{"version":"2.0"},"id":1}
            \\{"jsonrpc":"2.0","method":"initialize","params":{"version":"2.0"},"id":2}
        ;

        const allocator = std.testing.allocator;
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        var r = std.Io.Reader.fixed(input);
        var reader: JsonRpcReader = .init(allocator, &r);
        defer reader.deinit();

        const msg1 = try reader.readJsonObject(arena.allocator(), TestObject);
        const msg2 = try reader.readJsonObject(arena.allocator(), TestObject);

        try std.testing.expectEqualStrings("2.0", msg1.jsonrpc);
        try std.testing.expectEqualStrings("initialize", msg1.method);
        try std.testing.expectEqual(1, msg1.id);
        try std.testing.expectEqualStrings("2.0", msg1.params.version);

        try std.testing.expectEqualStrings("2.0", msg2.jsonrpc);
        try std.testing.expectEqualStrings("initialize", msg2.method);
        try std.testing.expectEqual(2, msg2.id);
        try std.testing.expectEqualStrings("2.0", msg2.params.version);

        try std.testing.expectError(error.EndOfStream, reader.readJsonObject(arena.allocator(), TestObject));
    }

    // test reading messages with headers
    {
        const input =
            \\Content-Length: 73
            \\
            \\{"jsonrpc":"2.0","method":"initialize","params":{"version":"2.0"},"id":1}Content-Length: 73
            \\
            \\{"jsonrpc":"2.0","method":"initialize","params":{"version":"2.0"},"id":2}
        ;

        const allocator = std.testing.allocator;
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        var r = std.Io.Reader.fixed(input);
        var reader: JsonRpcReader = .init(allocator, &r);
        defer reader.deinit();

        const msg1 = try reader.readJsonObject(arena.allocator(), TestObject);
        const msg2 = try reader.readJsonObject(arena.allocator(), TestObject);

        try std.testing.expectEqualStrings("2.0", msg1.jsonrpc);
        try std.testing.expectEqualStrings("initialize", msg1.method);
        try std.testing.expectEqual(1, msg1.id);
        try std.testing.expectEqualStrings("2.0", msg1.params.version);

        try std.testing.expectEqualStrings("2.0", msg2.jsonrpc);
        try std.testing.expectEqualStrings("initialize", msg2.method);
        try std.testing.expectEqual(2, msg2.id);
        try std.testing.expectEqualStrings("2.0", msg2.params.version);

        try std.testing.expectError(error.EndOfStream, reader.readJsonObject(arena.allocator(), TestObject));
    }
}

test readRawMessage {
    const allocator = std.testing.allocator;

    // test reading newline delimited messages
    {
        const input =
            \\{"jsonrpc":"2.0","id":1,"method":"initialize"}
            \\{"jsonrpc":"2.0","id":2,"method":"initialize"}
        ;
        var r = std.Io.Reader.fixed(input);
        var reader: JsonRpcReader = .init(allocator, &r);
        defer reader.deinit();

        const msg1 = try reader.readRawMessage();
        defer allocator.free(msg1);
        const msg2 = try reader.readRawMessage();
        defer allocator.free(msg2);

        try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}", msg1);
        try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"initialize\"}", msg2);
        try std.testing.expectError(error.EndOfStream, reader.readRawMessage());
    }

    // test reading messages with headers
    {
        const input =
            \\Content-Length: 46
            \\
            \\{"jsonrpc":"2.0","id":1,"method":"initialize"}Content-Length: 46
            \\
            \\{"jsonrpc":"2.0","id":2,"method":"initialize"}
        ;
        var r = std.Io.Reader.fixed(input);
        var reader: JsonRpcReader = .init(allocator, &r);
        defer reader.deinit();

        const msg1 = try reader.readRawMessage();
        defer allocator.free(msg1);
        const msg2 = try reader.readRawMessage();
        defer allocator.free(msg2);

        try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}", msg1);
        try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"initialize\"}", msg2);
        try std.testing.expectError(error.EndOfStream, reader.readRawMessage());
    }

    // test reading messages with lower-case header
    {
        const input =
            \\content-length: 46
            \\
            \\{"jsonrpc":"2.0","id":1,"method":"initialize"}
        ;
        var r = std.Io.Reader.fixed(input);
        var reader: JsonRpcReader = .init(allocator, &r);
        defer reader.deinit();

        const msg1 = try reader.readRawMessage();
        defer allocator.free(msg1);

        try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}", msg1);
        try std.testing.expectError(error.EndOfStream, reader.readRawMessage());
    }
}

test readRawMessageAlloc {
    // Allocate into a caller-supplied FixedBufferAllocator distinct from reader's allocator.
    {
        const input =
            \\{"jsonrpc":"2.0","id":1,"method":"initialize"}
            \\Content-Length: 46
            \\
            \\{"jsonrpc":"2.0","id":2,"method":"initialize"}
        ;
        var r = std.Io.Reader.fixed(input);
        var reader: JsonRpcReader = .init(std.testing.allocator, &r);
        defer reader.deinit();

        var caller_buf: [256]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&caller_buf);

        const msg1 = try reader.readRawMessageAlloc(fba.allocator());
        const msg2 = try reader.readRawMessageAlloc(fba.allocator());

        try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}", msg1);
        try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"initialize\"}", msg2);
        try std.testing.expectEqual(msg1.len + msg2.len, fba.end_index);
        try std.testing.expectError(error.EndOfStream, reader.readRawMessageAlloc(fba.allocator()));
    }

    // Allocate into std.testing.allocator while reader uses a separate FixedBufferAllocator.
    {
        const input =
            \\{"jsonrpc":"2.0","id":3,"method":"ping"}
        ;
        var reader_buf: [512]u8 = undefined;
        var reader_fba = std.heap.FixedBufferAllocator.init(&reader_buf);

        var r = std.Io.Reader.fixed(input);
        var reader: JsonRpcReader = .init(reader_fba.allocator(), &r);
        defer reader.deinit();

        const msg = try reader.readRawMessageAlloc(std.testing.allocator);
        defer std.testing.allocator.free(msg);

        try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"ping\"}", msg);
    }
}

test "readRawMessage - delimiter before EOF" {
    const allocator = std.testing.allocator;

    const input =
        \\{"jsonrpc":"2.0","id":1,"method":"initialize"}
        \\
    ;
    var r = std.Io.Reader.fixed(input);
    var reader: JsonRpcReader = .init(allocator, &r);
    defer reader.deinit();

    const msg1 = try reader.readRawMessage();
    defer allocator.free(msg1);

    try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}", msg1);
    try std.testing.expectError(error.EndOfStream, reader.readRawMessage());
}

test "readRawMessage - empty line" {
    const allocator = std.testing.allocator;

    const input =
        \\
        \\
    ;
    var r = std.Io.Reader.fixed(input);
    var reader: JsonRpcReader = .init(allocator, &r);
    defer reader.deinit();

    try std.testing.expectError(error.UnexpectedEndOfInput, reader.readRawMessage());
    try std.testing.expectError(error.EndOfStream, reader.readRawMessage());
}

test "readMessage classifies valid messages and distinguishes syntax vs envelope errors" {
    const allocator = std.testing.allocator;

    const input =
        \\{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}
        \\{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"s1"}}
        \\{ malformed json
        \\{"jsonrpc":"1.0","id":2,"method":"ping"}
        \\{"jsonrpc":"2.0","id":3}
        \\{"jsonrpc":"2.0","id":4,"result":{"ok":true}}
    ;

    var r = std.Io.Reader.fixed(input);
    var reader: JsonRpcReader = .init(allocator, &r);
    defer reader.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    // 1. Valid request
    {
        defer _ = arena.reset(.retain_capacity);
        const msg = try reader.readMessage(arena.allocator());
        try std.testing.expect(msg == .request);
        try std.testing.expect(msg.request.id.eql(.{ .integer = 1 }));
        try std.testing.expectEqualStrings("initialize", msg.request.method);
    }

    // 2. Valid notification
    {
        defer _ = arena.reset(.retain_capacity);
        const msg = try reader.readMessage(arena.allocator());
        try std.testing.expect(msg == .notification);
        try std.testing.expectEqualStrings("session/cancel", msg.notification.method);
    }

    // 3. Malformed JSON syntax
    try std.testing.expectError(error.SyntaxError, reader.readMessage(arena.allocator()));
    _ = arena.reset(.retain_capacity);

    // 4. Wrong jsonrpc version
    try std.testing.expectError(error.InvalidJsonRpcVersion, reader.readMessage(arena.allocator()));
    _ = arena.reset(.retain_capacity);

    // 5. Invalid envelope structure
    try std.testing.expectError(error.InvalidMessage, reader.readMessage(arena.allocator()));
    _ = arena.reset(.retain_capacity);

    // 6. Recovery on subsequent valid response
    {
        defer _ = arena.reset(.retain_capacity);
        const msg = try reader.readMessage(arena.allocator());
        try std.testing.expect(msg == .response);
        try std.testing.expect(msg.response.id.eql(.{ .integer = 4 }));
        try std.testing.expect(msg.response.payload == .result);
    }

    // 7. EOF
    try std.testing.expectError(error.EndOfStream, reader.readMessage(arena.allocator()));
}

test "readMessage with distinct allocator, CRLF headers, size limit, and allow_headers=false" {
    const allocator = std.testing.allocator;

    // 1. Distinct allocator + CRLF + tab whitespace + extra Content-Type header
    {
        const input =
            "Content-Length:\t46\r\n" ++
            "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n" ++
            "\r\n" ++
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}";
        var reader_buf: [512]u8 = undefined;
        var reader_fba = std.heap.FixedBufferAllocator.init(&reader_buf);

        var r = std.Io.Reader.fixed(input);
        var reader: JsonRpcReader = .init(reader_fba.allocator(), &r);
        defer reader.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const msg = try reader.readMessage(arena.allocator());
        try std.testing.expect(msg == .request);
        try std.testing.expect(msg.request.id.eql(.{ .integer = 1 }));
        try std.testing.expectEqualStrings("initialize", msg.request.method);
    }

    // 2. max_message_bytes rejects oversized lines and Content-Length bodies
    {
        const oversized_line = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}\n";
        var r = std.Io.Reader.fixed(oversized_line);
        var reader: JsonRpcReader = .initWithOptions(allocator, &r, .{ .max_message_bytes = 16 });
        defer reader.deinit();
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        try std.testing.expectError(error.MessageTooLarge, reader.readMessage(arena.allocator()));
    }
    {
        const oversized_header = "Content-Length: 100\r\n\r\n{}";
        var r = std.Io.Reader.fixed(oversized_header);
        var reader: JsonRpcReader = .initWithOptions(allocator, &r, .{ .max_message_bytes = 32 });
        defer reader.deinit();
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        try std.testing.expectError(error.MessageTooLarge, reader.readMessage(arena.allocator()));
    }

    // 3. allow_headers = false treats Content-Length as a raw line (syntax error)
    {
        const framed = "Content-Length: 46\r\n\r\n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}";
        var r = std.Io.Reader.fixed(framed);
        var reader: JsonRpcReader = .initWithOptions(allocator, &r, .{ .allow_headers = false });
        defer reader.deinit();
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        try std.testing.expectError(error.SyntaxError, reader.readMessage(arena.allocator()));
    }

    // 4. Buffer OOM maps to error.OutOfMemory (not error.WriteFailed)
    {
        const input = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}\n";
        var r = std.Io.Reader.fixed(input);
        var reader: JsonRpcReader = .init(std.testing.failing_allocator, &r);
        defer reader.deinit();
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        try std.testing.expectError(error.OutOfMemory, reader.readMessage(arena.allocator()));
    }

    // 5. Header count and cumulative header byte caps reject excessive headers
    {
        const many_headers =
            "Content-Length: 2\r\n" ++
            "X-H1: a\r\n" ++
            "X-H2: b\r\n" ++
            "X-H3: c\r\n" ++
            "\r\n{}";
        var r = std.Io.Reader.fixed(many_headers);
        var reader: JsonRpcReader = .initWithOptions(allocator, &r, .{ .max_header_lines = 3 });
        defer reader.deinit();
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        try std.testing.expectError(error.MessageTooLarge, reader.readMessage(arena.allocator()));
    }
    {
        const bulky_headers =
            "Content-Length: 2\r\n" ++
            "X-Pad: 0123456789abcdef0123456789abcdef\r\n" ++
            "\r\n{}";
        var r = std.Io.Reader.fixed(bulky_headers);
        var reader: JsonRpcReader = .initWithOptions(allocator, &r, .{ .max_header_bytes = 32 });
        defer reader.deinit();
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        try std.testing.expectError(error.MessageTooLarge, reader.readMessage(arena.allocator()));
    }
}

test "readMessage OOM cleanup across scratch and caller arena" {
    const base_alloc = std.testing.allocator;
    const input =
        \\Content-Length: 77
        \\
        \\{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"s1"}}
        \\{"jsonrpc":"2.0","id":4,"result":{"ok":true}}
    ;

    // 1. Scratch (reader.allocator) OOM sweep while caller arena uses base_alloc.
    {
        var fail_idx: usize = 0;
        while (true) : (fail_idx += 1) {
            var failing = std.testing.FailingAllocator.init(base_alloc, .{ .fail_index = fail_idx });
            var r = std.Io.Reader.fixed(input);
            var reader: JsonRpcReader = .init(failing.allocator(), &r);
            defer reader.deinit();

            var arena = std.heap.ArenaAllocator.init(base_alloc);
            defer arena.deinit();

            var ok = true;
            for (0..3) |_| {
                _ = reader.readMessage(arena.allocator()) catch |err| {
                    try std.testing.expect(failing.has_induced_failure);
                    try std.testing.expectEqual(error.OutOfMemory, err);
                    ok = false;
                    break;
                };
            }
            if (ok) break;
        }
    }

    // 2. Caller arena OOM sweep (every individual arena allocation tested) while scratch uses base_alloc.
    {
        var fail_idx: usize = 0;
        while (true) : (fail_idx += 1) {
            var r = std.Io.Reader.fixed(input);
            var reader: JsonRpcReader = .init(base_alloc, &r);
            defer reader.deinit();

            var backing_arena = std.heap.ArenaAllocator.init(base_alloc);
            defer backing_arena.deinit();
            var failing_arena = std.testing.FailingAllocator.init(backing_arena.allocator(), .{ .fail_index = fail_idx });

            var ok = true;
            for (0..3) |_| {
                _ = reader.readMessage(failing_arena.allocator()) catch |err| {
                    try std.testing.expect(failing_arena.has_induced_failure);
                    try std.testing.expectEqual(error.OutOfMemory, err);
                    ok = false;
                    break;
                };
            }
            if (ok) break;
        }
    }
}
