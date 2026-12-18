//! Shared JSON serialization utilities.

const std = @import("std");

const Allocator = std.mem.Allocator;

/// Writes the fields of a struct or the active field of a tagged union to `jw`,
/// skipping fields that are optional and have a `null` value.
///
/// Useful when implementing a custom `jsonStringify` that writes additional fields
/// (such as a discriminator tag) before the payload's own fields.
pub fn stringifyFields(object: anytype, jw: anytype) !void {
    switch (@typeInfo(@TypeOf(object))) {
        .@"struct" => |s| {
            inline for (s.field_names, s.field_types) |field_name, FieldType| {
                const value = @field(object, field_name);
                if (@typeInfo(FieldType) != .optional or value != null) {
                    try jw.objectField(field_name);
                    try jw.write(value);
                }
            }
        },
        .@"union" => |u| {
            if (u.tag_type == null) {
                @compileError("stringifyFields only supports struct and tagged union types");
            }
            switch (object) {
                inline else => |payload, tag| {
                    const PayloadType = @TypeOf(payload);
                    if (@typeInfo(PayloadType) != .optional or payload != null) {
                        try jw.objectField(@tagName(tag));
                        try jw.write(payload);
                    }
                },
            }
        },
        else => @compileError("stringifyFields only supports struct and tagged union types"),
    }
}

/// Serializes `value` to an owned JSON byte slice using `allocator` and `options`.
/// Caller owns the returned memory and must free it with `allocator`.
pub fn stringifyAlloc(
    allocator: Allocator,
    value: anytype,
    options: std.json.Stringify.Options,
) Allocator.Error![]u8 {
    var write_buffer: std.Io.Writer.Allocating = .init(allocator);
    defer write_buffer.deinit();
    var stringifier = std.json.Stringify{
        .writer = &write_buffer.writer,
        .options = options,
    };
    // std.json.Stringify writes to std.Io.Writer.Allocating, which only fails on OOM.
    stringifier.write(value) catch return error.OutOfMemory;
    return try write_buffer.toOwnedSlice();
}

test "stringifyFields handles structs with optional fields" {
    const allocator = std.testing.allocator;

    const TestStruct = struct {
        foo: []const u8,
        bar: ?i32 = null,
        baz: ?bool = null,
    };

    const obj = TestStruct{
        .foo = "hello",
        .bar = 42,
        .baz = null,
    };

    var buffer = std.Io.Writer.Allocating.init(allocator);
    defer buffer.deinit();

    var stringifier = std.json.Stringify{
        .writer = &buffer.writer,
        .options = .{},
    };

    try stringifier.beginObject();
    try stringifier.objectField("extra");
    try stringifier.write("prefix");
    try stringifyFields(obj, &stringifier);
    try stringifier.endObject();

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, buffer.written(), .{});
    defer parsed.deinit();

    const map = parsed.value.object;
    try std.testing.expectEqualStrings("prefix", map.get("extra").?.string);
    try std.testing.expectEqualStrings("hello", map.get("foo").?.string);
    try std.testing.expectEqual(@as(i64, 42), map.get("bar").?.integer);
    try std.testing.expect(map.get("baz") == null);
}

test "stringifyFields handles multi-variant tagged unions" {
    const allocator = std.testing.allocator;

    const TestUnion = union(enum) {
        text: []const u8,
        count: i64,
        maybe_flag: ?bool,
    };

    const cases = [_]struct {
        val: TestUnion,
        expected: []const u8,
    }{
        .{ .val = .{ .text = "abc" }, .expected = "{\"type\":\"text\",\"text\":\"abc\"}" },
        .{ .val = .{ .count = 7 }, .expected = "{\"type\":\"count\",\"count\":7}" },
        .{ .val = .{ .maybe_flag = null }, .expected = "{\"type\":\"maybe_flag\"}" },
        .{ .val = .{ .maybe_flag = true }, .expected = "{\"type\":\"maybe_flag\",\"maybe_flag\":true}" },
    };

    for (cases) |c| {
        var buffer = std.Io.Writer.Allocating.init(allocator);
        defer buffer.deinit();

        var stringifier = std.json.Stringify{
            .writer = &buffer.writer,
            .options = .{},
        };

        try stringifier.beginObject();
        try stringifier.objectField("type");
        try stringifier.write(@tagName(c.val));
        try stringifyFields(c.val, &stringifier);
        try stringifier.endObject();

        try std.testing.expectEqualStrings(c.expected, buffer.written());
    }
}

test "stringifyAlloc serializes values with provided options" {
    const allocator = std.testing.allocator;

    const Payload = struct {
        name: []const u8,
        opt: ?i64 = null,
    };

    const default_json = try stringifyAlloc(allocator, Payload{ .name = "a", .opt = null }, .{});
    defer allocator.free(default_json);
    try std.testing.expectEqualStrings("{\"name\":\"a\",\"opt\":null}", default_json);

    const omitted_json = try stringifyAlloc(allocator, Payload{ .name = "a", .opt = null }, .{ .emit_null_optional_fields = false });
    defer allocator.free(omitted_json);
    try std.testing.expectEqualStrings("{\"name\":\"a\"}", omitted_json);
}
