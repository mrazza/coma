//! WHATWG Server-Sent Events (SSE) stream reader.
//!
//! Reads and dispatches SSE events from any `*std.Io.Reader`, supporting `LF`,
//! `CRLF`, and bare `CR` line endings, multi-line `data:` joining, comment lines,
//! `event:` types, `id:` tracking, UTF-8 BOM stripping, and configurable event size caps.
//!
//! This struct is NOT thread-safe.

const std = @import("std");

const Allocator = std.mem.Allocator;
const Io = std.Io;

const SseReader = @This();

pub const Options = struct {
    /// Maximum allowed bytes for an individual line or accumulated event payload/field.
    max_event_bytes: usize = 16 * 1024 * 1024,
};

/// A single dispatched SSE event whose slices borrow from `SseReader`'s internal
/// buffers until the next call to `nextEvent()` or `deinit()`.
pub const Event = struct {
    /// Event type from `event:` field, or `"message"` when omitted.
    event_type: []const u8,
    /// Accumulated `data:` lines joined by `'\n'`. Guaranteed non-empty.
    data: []const u8,
    /// Last seen `id:` value (persists across events per WHATWG SSE spec).
    last_event_id: ?[]const u8,
};

pub const Error = error{
    EventTooLarge,
    ReadFailed,
    OutOfMemory,
};

allocator: Allocator,
reader: *Io.Reader,
options: Options,
line_buf: std.ArrayList(u8) = .empty,
data_buf: std.ArrayList(u8) = .empty,
event_type_buf: std.ArrayList(u8) = .empty,
last_event_id_buf: std.ArrayList(u8) = .empty,
has_last_event_id: bool = false,
has_data: bool = false,
skip_lf: bool = false,
seen_first_line: bool = false,

/// Initializes a new `SseReader` with default options.
pub fn init(allocator: Allocator, reader: *Io.Reader) SseReader {
    return initWithOptions(allocator, reader, .{});
}

/// Initializes a new `SseReader` with explicit size limits.
pub fn initWithOptions(allocator: Allocator, reader: *Io.Reader, options: Options) SseReader {
    return .{
        .allocator = allocator,
        .reader = reader,
        .options = options,
    };
}

/// Releases all internal buffers owned by this `SseReader`.
pub fn deinit(self: *SseReader) void {
    self.line_buf.deinit(self.allocator);
    self.data_buf.deinit(self.allocator);
    self.event_type_buf.deinit(self.allocator);
    self.last_event_id_buf.deinit(self.allocator);
    self.* = undefined;
}

/// Reads the next non-empty SSE event from the stream.
///
/// Returns `null` on clean end-of-stream (discarding any incomplete trailing event
/// without a terminating blank line, per the WHATWG SSE specification).
/// Returned slices borrow from internal buffers and are invalidated by the next
/// `nextEvent()` or `deinit()` call.
pub fn nextEvent(self: *SseReader) Error!?Event {
    self.data_buf.clearRetainingCapacity();
    self.event_type_buf.clearRetainingCapacity();
    self.has_data = false;

    while (true) {
        var line = (try self.readLine()) orelse return null;

        if (!self.seen_first_line) {
            self.seen_first_line = true;
            if (std.mem.startsWith(u8, line, "\xEF\xBB\xBF")) {
                line = line[3..];
            }
        }

        if (line.len == 0) {
            // Blank line triggers event dispatch. Per WHATWG SSE §9.2.6, events with an
            // empty data buffer (including priming events like `id: 1\ndata:\n\n`) are
            // not dispatched, while `last_event_id` is preserved.
            if (!self.has_data or self.data_buf.items.len == 0) {
                self.data_buf.clearRetainingCapacity();
                self.event_type_buf.clearRetainingCapacity();
                self.has_data = false;
                continue;
            }
            return .{
                .event_type = if (self.event_type_buf.items.len > 0) self.event_type_buf.items else "message",
                .data = self.data_buf.items,
                .last_event_id = if (self.has_last_event_id) self.last_event_id_buf.items else null,
            };
        }

        // Comment line.
        if (line[0] == ':') continue;

        const field: []const u8, const value: []const u8 = if (std.mem.indexOfScalar(u8, line, ':')) |colon_idx| blk: {
            const raw_val = line[colon_idx + 1 ..];
            // Strip at most one leading U+0020 SPACE after ':' per WHATWG SSE spec.
            const trimmed = if (raw_val.len > 0 and raw_val[0] == ' ') raw_val[1..] else raw_val;
            break :blk .{ line[0..colon_idx], trimmed };
        } else .{ line, "" };

        if (std.mem.eql(u8, field, "data")) {
            const sep_len: usize = if (self.has_data) 1 else 0;
            if (self.data_buf.items.len +| sep_len +| value.len > self.options.max_event_bytes) {
                return error.EventTooLarge;
            }
            if (self.has_data) {
                try self.data_buf.append(self.allocator, '\n');
            }
            try self.data_buf.appendSlice(self.allocator, value);
            self.has_data = true;
        } else if (std.mem.eql(u8, field, "event")) {
            if (value.len > self.options.max_event_bytes) {
                return error.EventTooLarge;
            }
            self.event_type_buf.clearRetainingCapacity();
            try self.event_type_buf.appendSlice(self.allocator, value);
        } else if (std.mem.eql(u8, field, "id")) {
            // Per WHATWG SSE spec, ignore `id` if the value contains a U+0000 NULL character.
            if (std.mem.indexOfScalar(u8, value, 0) == null) {
                if (value.len > self.options.max_event_bytes) {
                    return error.EventTooLarge;
                }
                self.last_event_id_buf.clearRetainingCapacity();
                try self.last_event_id_buf.appendSlice(self.allocator, value);
                self.has_last_event_id = true;
            }
        }
        // `retry` and unknown fields are ignored.
    }
}

/// Reads a single line terminated by `\r\n`, `\n`, or `\r`.
/// Returns `null` on EOF before any bytes were read for the line.
fn readLine(self: *SseReader) Error!?[]const u8 {
    self.line_buf.clearRetainingCapacity();

    if (self.skip_lf) {
        self.skip_lf = false;
        const next_byte = self.reader.peekByte() catch |err| switch (err) {
            error.EndOfStream => return null,
            error.ReadFailed => return error.ReadFailed,
        };
        if (next_byte == '\n') {
            self.reader.toss(1);
        }
    }

    while (true) {
        const buf = self.reader.buffered();
        if (buf.len > 0) {
            if (std.mem.indexOfAny(u8, buf, "\r\n")) |idx| {
                if (self.line_buf.items.len +| idx > self.options.max_event_bytes) {
                    return error.EventTooLarge;
                }
                try self.line_buf.appendSlice(self.allocator, buf[0..idx]);
                const delim = buf[idx];
                self.reader.toss(idx + 1);
                if (delim == '\r') {
                    // Defer checking for a paired '\n' until the next `readLine()` call so
                    // an event terminated by `\r\n\r\n` dispatches immediately without
                    // blocking on the next read from a live stream.
                    self.skip_lf = true;
                }
                return self.line_buf.items;
            }

            if (self.line_buf.items.len +| buf.len > self.options.max_event_bytes) {
                return error.EventTooLarge;
            }
            try self.line_buf.appendSlice(self.allocator, buf);
            self.reader.toss(buf.len);
        }

        self.reader.fillMore() catch |err| switch (err) {
            error.EndOfStream => {
                if (self.line_buf.items.len == 0) return null;
                return self.line_buf.items;
            },
            error.ReadFailed => return error.ReadFailed,
        };
    }
}

// --- Tests ---

test "SseReader parses standard events, multi-line data, comments, event types, and ids" {
    const allocator = std.testing.allocator;
    const stream =
        ": keepalive comment\n" ++
        "id: evt-1\n" ++
        "data: line1\n" ++
        "data:  line2\n" ++
        "data:line3\n" ++
        "retry: 3000\n" ++
        "unknown: ignored\n" ++
        "\n" ++
        "event: custom.type\n" ++
        "data: payload\n" ++
        "\n";

    var r = Io.Reader.fixed(stream);
    var sse = SseReader.init(allocator, &r);
    defer sse.deinit();

    const e1 = (try sse.nextEvent()).?;
    try std.testing.expectEqualStrings("message", e1.event_type);
    try std.testing.expectEqualStrings("line1\n line2\nline3", e1.data);
    try std.testing.expectEqualStrings("evt-1", e1.last_event_id.?);

    const e2 = (try sse.nextEvent()).?;
    try std.testing.expectEqualStrings("custom.type", e2.event_type);
    try std.testing.expectEqualStrings("payload", e2.data);
    // `last_event_id` persists across subsequent events when not overridden.
    try std.testing.expectEqualStrings("evt-1", e2.last_event_id.?);

    try std.testing.expectEqual(@as(?Event, null), try sse.nextEvent());
}

test "SseReader supports LF, CRLF, bare CR, and leading UTF-8 BOM" {
    const allocator = std.testing.allocator;

    // UTF-8 BOM + CRLF
    {
        const input = "\xEF\xBB\xBFevent: msg\r\ndata: hello\r\n\r\ndata: world\r\n\r\n";
        var r = Io.Reader.fixed(input);
        var sse = SseReader.init(allocator, &r);
        defer sse.deinit();

        const e1 = (try sse.nextEvent()).?;
        try std.testing.expectEqualStrings("msg", e1.event_type);
        try std.testing.expectEqualStrings("hello", e1.data);

        const e2 = (try sse.nextEvent()).?;
        try std.testing.expectEqualStrings("message", e2.event_type);
        try std.testing.expectEqualStrings("world", e2.data);

        try std.testing.expectEqual(@as(?Event, null), try sse.nextEvent());
    }

    // Bare CR line endings
    {
        const input = "data: a\rdata: b\r\rdata: c\r\r";
        var r = Io.Reader.fixed(input);
        var sse = SseReader.init(allocator, &r);
        defer sse.deinit();

        const e1 = (try sse.nextEvent()).?;
        try std.testing.expectEqualStrings("a\nb", e1.data);

        const e2 = (try sse.nextEvent()).?;
        try std.testing.expectEqualStrings("c", e2.data);

        try std.testing.expectEqual(@as(?Event, null), try sse.nextEvent());
    }
}

test "SseReader skips empty priming events, preserves id, ignores null-containing id, and discards unterminated trailing event" {
    const allocator = std.testing.allocator;
    const input =
        "id: prime-1\n" ++
        "data:\n" ++
        "\n" ++
        "id: bad\x00id\n" ++
        "data: real-payload\n" ++
        "\n" ++
        "data: unterminated-without-blank-line\n";

    var r = Io.Reader.fixed(input);
    var sse = SseReader.init(allocator, &r);
    defer sse.deinit();

    const e1 = (try sse.nextEvent()).?;
    try std.testing.expectEqualStrings("message", e1.event_type);
    try std.testing.expectEqualStrings("real-payload", e1.data);
    try std.testing.expectEqualStrings("prime-1", e1.last_event_id.?);

    try std.testing.expectEqual(@as(?Event, null), try sse.nextEvent());
}

test "SseReader enforces max_event_bytes on lines and accumulated data" {
    const allocator = std.testing.allocator;

    // Oversized single line
    {
        const input = "data: 0123456789abcdef0123456789abcdef\n\n";
        var r = Io.Reader.fixed(input);
        var sse = SseReader.initWithOptions(allocator, &r, .{ .max_event_bytes = 16 });
        defer sse.deinit();
        try std.testing.expectError(error.EventTooLarge, sse.nextEvent());
    }

    // Oversized multi-line accumulated data
    {
        const input = "data: 0123456789\ndata: 0123456789\n\n";
        var r = Io.Reader.fixed(input);
        var sse = SseReader.initWithOptions(allocator, &r, .{ .max_event_bytes = 16 });
        defer sse.deinit();
        try std.testing.expectError(error.EventTooLarge, sse.nextEvent());
    }
}

test "SseReader dispatches CRLF-terminated event immediately without blocking on next read" {
    const allocator = std.testing.allocator;

    // Custom reader that yields one CRLF-terminated event and then returns ReadFailed
    // if another read is attempted before the caller expects one.
    const OneShotReader = struct {
        reader: Io.Reader,
        payload: []const u8,
        sent: bool = false,
        read_after_sent: bool = false,

        fn init(payload: []const u8, buf: []u8) @This() {
            return .{
                .reader = .{
                    .vtable = &.{ .stream = stream },
                    .buffer = buf,
                    .seek = 0,
                    .end = 0,
                },
                .payload = payload,
            };
        }

        fn stream(r: *Io.Reader, w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
            const self: *@This() = @fieldParentPtr("reader", r);
            if (!self.sent) {
                self.sent = true;
                const n = limit.minInt(self.payload.len);
                return w.write(self.payload[0..n]) catch return error.WriteFailed;
            }
            self.read_after_sent = true;
            return error.EndOfStream;
        }
    };

    var oneshot_buf: [128]u8 = undefined;
    var oneshot = OneShotReader.init("event: message\r\ndata: {\"ok\":true}\r\n\r\n", &oneshot_buf);
    var sse = SseReader.init(allocator, &oneshot.reader);
    defer sse.deinit();

    const ev = (try sse.nextEvent()).?;
    try std.testing.expectEqualStrings("message", ev.event_type);
    try std.testing.expectEqualStrings("{\"ok\":true}", ev.data);
    // Crucial: event was dispatched without triggering a second read on the stream.
    try std.testing.expect(!oneshot.read_after_sent);

    try std.testing.expectEqual(@as(?Event, null), try sse.nextEvent());
    try std.testing.expect(oneshot.read_after_sent);
}

test "SseReader OOM sweep leaks nothing" {
    const base_alloc = std.testing.allocator;
    const input =
        "id: 42\n" ++
        "event: update\n" ++
        "data: line1\n" ++
        "data: line2\n" ++
        "\n";

    var fail_idx: usize = 0;
    while (true) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(base_alloc, .{ .fail_index = fail_idx });
        var r = Io.Reader.fixed(input);
        var sse = SseReader.init(failing.allocator(), &r);
        defer sse.deinit();

        const maybe_ev = sse.nextEvent() catch |err| {
            try std.testing.expect(failing.has_induced_failure);
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        if (!failing.has_induced_failure) {
            const ev = maybe_ev.?;
            try std.testing.expectEqualStrings("update", ev.event_type);
            try std.testing.expectEqualStrings("line1\nline2", ev.data);
            try std.testing.expectEqualStrings("42", ev.last_event_id.?);
            break;
        }
    }
}
