const std = @import("std");
const build_options = @import("build_options");

/// Semantic version of the COMA package (sourced from `build.zig.zon`).
pub const version: []const u8 = build_options.version;

test "version is non-empty" {
    try std.testing.expect(version.len > 0);
}

test {
    std.testing.refAllDecls(@This());
}
