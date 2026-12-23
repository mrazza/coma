//! Accessor and argv builder for the compiled `test_helper` test executable.
//!
//! Only analyzed when referenced from tests (where `build.zig` injects `test_options`).

const std = @import("std");

/// Returns the absolute path to the compiled `test_helper` executable.
pub fn path() []const u8 {
    const opts = @import("test_options");
    return comptime if (std.fs.path.isAbsolute(opts.test_helper_exe))
        opts.test_helper_exe
    else
        opts.build_root ++ std.fs.path.sep_str ++ opts.test_helper_exe;
}

/// Argv builder for `agent.Tool.BuiltIn.Shell.makeTool` that splits a whitespace-delimited
/// command string into `[test_helper_exe, arg0, arg1, ...]`.
pub fn makeArgv(allocator: std.mem.Allocator, command: []const u8) std.mem.Allocator.Error![]const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    errdefer list.deinit(allocator);

    try list.append(allocator, path());

    var it = std.mem.tokenizeScalar(u8, command, ' ');
    while (it.next()) |tok| {
        try list.append(allocator, tok);
    }

    return try list.toOwnedSlice(allocator);
}

test "helper_exe path is absolute and makeArgv builds expected argv" {
    const exe_path = path();
    try std.testing.expect(std.fs.path.isAbsolute(exe_path));

    const argv = try makeArgv(std.testing.allocator, "echo hello world");
    defer std.testing.allocator.free(argv);

    try std.testing.expectEqual(@as(usize, 4), argv.len);
    try std.testing.expectEqualStrings(exe_path, argv[0]);
    try std.testing.expectEqualStrings("echo", argv[1]);
    try std.testing.expectEqualStrings("hello", argv[2]);
    try std.testing.expectEqualStrings("world", argv[3]);
}
