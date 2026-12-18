//! Shared filesystem path utilities.

const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;
const Io = std.Io;

/// Validates that `path` is absolute and points to an existing directory on the host filesystem,
/// returning its canonicalized path allocated with `allocator`, or `null` if invalid or non-existent.
pub fn resolveDirectoryPath(allocator: Allocator, io: Io, path: []const u8) Allocator.Error!?[]u8 {
    if (!std.fs.path.isAbsolute(path)) return null;
    var dir = Io.Dir.openDirAbsolute(io, path, .{}) catch return null;
    defer dir.close(io);

    var buf: [Io.Dir.max_path_bytes]u8 = undefined;
    const len = dir.realPath(io, &buf) catch return null;
    return try allocator.dupe(u8, buf[0..len]);
}

test resolveDirectoryPath {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "sub", .default_dir);
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    // Valid directory
    {
        const resolved = (try resolveDirectoryPath(allocator, io, tmp_path)).?;
        defer allocator.free(resolved);
        try std.testing.expectEqualStrings(tmp_path, resolved);
    }

    // Relative and empty paths return null
    try std.testing.expectEqual(null, try resolveDirectoryPath(allocator, io, "relative/path"));
    try std.testing.expectEqual(null, try resolveDirectoryPath(allocator, io, ""));

    // Non-existent absolute path returns null
    {
        const missing = try std.fs.path.join(allocator, &.{ tmp_path, "does_not_exist" });
        defer allocator.free(missing);
        try std.testing.expectEqual(null, try resolveDirectoryPath(allocator, io, missing));
    }

    // Existing regular file returns null
    {
        const f = try tmp.dir.createFile(io, "not_a_dir.txt", .{});
        f.close(io);
        const file_path = try std.fs.path.join(allocator, &.{ tmp_path, "not_a_dir.txt" });
        defer allocator.free(file_path);
        try std.testing.expectEqual(null, try resolveDirectoryPath(allocator, io, file_path));
    }

    // '..' canonicalization
    {
        const uncanonical = try std.fs.path.join(allocator, &.{ tmp_path, "sub", ".." });
        defer allocator.free(uncanonical);
        const resolved = (try resolveDirectoryPath(allocator, io, uncanonical)).?;
        defer allocator.free(resolved);
        try std.testing.expectEqualStrings(tmp_path, resolved);
    }

    // Symlink canonicalization on POSIX
    if (builtin.os.tag != .windows) {
        var tmp_target = std.testing.tmpDir(.{});
        defer tmp_target.cleanup();
        const target_path = try tmp_target.parent_dir.realPathFileAlloc(io, &tmp_target.sub_path, allocator);
        defer allocator.free(target_path);

        try tmp.dir.symLink(io, target_path, "link_to_target", .{ .is_directory = true });
        const link_path = try std.fs.path.join(allocator, &.{ tmp_path, "link_to_target" });
        defer allocator.free(link_path);

        const resolved = (try resolveDirectoryPath(allocator, io, link_path)).?;
        defer allocator.free(resolved);
        try std.testing.expectEqualStrings(target_path, resolved);
    }
}
