//! Shared UTF-8 utilities.

const std = @import("std");

const Allocator = std.mem.Allocator;

/// Replaces invalid UTF-8 byte sequences with the Unicode replacement character U+FFFD.
/// Caller owns the returned slice and must free it with `allocator`.
pub fn sanitize(allocator: Allocator, input: []const u8) Allocator.Error![]u8 {
    if (std.unicode.utf8ValidateSlice(input)) {
        return try allocator.dupe(u8, input);
    }

    var out: std.ArrayList(u8) = try .initCapacity(allocator, input.len);
    defer out.deinit(allocator);

    var i: usize = 0;
    while (i < input.len) {
        const cp_len = std.unicode.utf8ByteSequenceLength(input[i]) catch {
            try out.appendSlice(allocator, "\xEF\xBF\xBD");
            i += 1;
            continue;
        };

        if (i + cp_len > input.len) {
            try out.appendSlice(allocator, "\xEF\xBF\xBD");
            break;
        }

        if (std.unicode.utf8Decode(input[i .. i + cp_len])) |_| {
            try out.appendSlice(allocator, input[i .. i + cp_len]);
            i += cp_len;
        } else |_| {
            try out.appendSlice(allocator, "\xEF\xBF\xBD");
            i += 1;
        }
    }

    return try out.toOwnedSlice(allocator);
}

test sanitize {
    const allocator = std.testing.allocator;

    const valid = "Hello, world! 123";
    const s_valid = try sanitize(allocator, valid);
    defer allocator.free(s_valid);
    try std.testing.expectEqualStrings(valid, s_valid);

    const invalid = "bad \xFF\xFE bytes";
    const s_invalid = try sanitize(allocator, invalid);
    defer allocator.free(s_invalid);
    try std.testing.expectEqualStrings("bad \xEF\xBF\xBD\xEF\xBF\xBD bytes", s_invalid);

    const truncated = "ok \xE2\x82";
    const s_truncated = try sanitize(allocator, truncated);
    defer allocator.free(s_truncated);
    try std.testing.expectEqualStrings("ok \xEF\xBF\xBD", s_truncated);
}
