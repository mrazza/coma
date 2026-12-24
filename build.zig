const std = @import("std");
const manifest = @import("build.zig.zon");

// Although this function looks imperative, it does not perform the build
// directly and instead it mutates the build graph (`b`) that will be then
// executed by an external runner. The functions in `std.Build` implement a DSL
// for defining build steps and express dependencies between them, allowing the
// build runner to parallelize the build automatically (and the cache system to
// know when a step doesn't need to be re-run).
pub fn build(b: *std.Build) void {
    // Standard target options allow the person running `zig build` to choose
    // what target to build for. Here we do not override the defaults, which
    // means any target is allowed, and the default is native. Other options
    // for restricting supported target set are available.
    const target = b.standardTargetOptions(.{});
    // Standard optimization options allow the person running `zig build` to select
    // between Debug, ReleaseSafe, ReleaseFast, and ReleaseSmall. Here we do not
    // set a preferred release mode, allowing the user to decide how to optimize.
    const optimize = b.standardOptimizeOption(.{});
    // of this build script using `b.option()`. All defined flags (including
    // target and optimize options) will be listed when running `zig build --help`
    // in this directory.

    const build_options = b.addOptions();
    build_options.addOption([]const u8, "version", manifest.version);
    const build_options_mod = build_options.createModule();

    const common = b.addModule("common", .{
        .root_source_file = b.path("src/common/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const llm = b.addModule("llm", .{
        .root_source_file = b.path("src/llm/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const testing = b.addModule("testing", .{
        .root_source_file = b.path("src/testing/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "llm", .module = llm },
        },
    });

    const provider = b.addModule("provider", .{
        .root_source_file = b.path("src/provider/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "common", .module = common },
            .{ .name = "llm", .module = llm },
            .{ .name = "testing", .module = testing },
        },
    });

    const mcp = b.addModule("mcp", .{
        .root_source_file = b.path("src/mcp/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "common", .module = common },
            .{ .name = "llm", .module = llm },
            .{ .name = "build_options", .module = build_options_mod },
        },
    });

    const agent = b.addModule("agent", .{
        .root_source_file = b.path("src/agent/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "common", .module = common },
            .{ .name = "llm", .module = llm },
            .{ .name = "provider", .module = provider },
            .{ .name = "mcp", .module = mcp },
            .{ .name = "testing", .module = testing },
        },
    });

    const acp = b.addModule("acp", .{
        .root_source_file = b.path("src/acp/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "common", .module = common },
            .{ .name = "agent", .module = agent },
            .{ .name = "llm", .module = llm },
            .{ .name = "testing", .module = testing },
            .{ .name = "build_options", .module = build_options_mod },
        },
    });

    // This creates a module, which represents a collection of source files alongside
    // some compilation options, such as optimization mode and linked system libraries.
    // Zig modules are the preferred way of making Zig code available to consumers.
    // addModule defines a module that we intend to make available for importing
    // to our consumers. We must give it a name because a Zig package can expose
    // multiple modules and consumers will need to be able to specify which
    // module they want to access.
    const mod = b.addModule("coma", .{
        // The root source file is the "entry point" of this module. Users of
        // this module will only be able to access public declarations contained
        // in this file, which means that if you have declarations that you
        // intend to expose to consumers that were defined in other files part
        // of this module, you will have to make sure to re-export them from
        // the root file.
        .root_source_file = b.path("src/root.zig"),
        // Later on we'll use this module as the root module of a test executable
        // which requires us to specify a target.
        .target = target,
        .imports = &.{
            .{ .name = "common", .module = common },
            .{ .name = "llm", .module = llm },
            .{ .name = "provider", .module = provider },
            .{ .name = "agent", .module = agent },
            .{ .name = "mcp", .module = mcp },
            .{ .name = "acp", .module = acp },
            .{ .name = "build_options", .module = build_options_mod },
        },
    });

    // Here we define an executable. An executable needs to have a root module
    // which needs to expose a `main` function. While we could add a main function
    // to the module defined above, it's sometimes preferable to split business
    // logic and the CLI into two separate modules.
    //
    // If your goal is to create a Zig library for others to use, consider if
    // it might benefit from also exposing a CLI tool. A parser library for a
    // data serialization format could also bundle a CLI syntax checker, for example.
    //
    // If instead your goal is to create an executable, consider if users might
    // be interested in also being able to embed the core functionality of your
    // program in their own executable in order to avoid the overhead involved in
    // subprocessing your CLI tool.
    //
    // If neither case applies to you, feel free to delete the declaration you
    // don't need and to put everything under a single module.
    const exe = b.addExecutable(.{
        .name = "coma",
        .root_module = b.createModule(.{
            // b.createModule defines a new module just like b.addModule but,
            // unlike b.addModule, it does not expose the module to consumers of
            // this package, which is why in this case we don't have to give it a name.
            .root_source_file = b.path("src/main.zig"),
            // Target and optimization levels must be explicitly wired in when
            // defining an executable or library (in the root module), and you
            // can also hardcode a specific target for an executable or library
            // definition if desireable (e.g. firmware for embedded devices).
            .target = target,
            .optimize = optimize,
            // List of modules available for import in source files part of the
            // root module.
            .imports = &.{
                // Here "coma" is the name you will use in your source code to
                // import this module (e.g. `@import("coma")`). The name is
                // repeated because you are allowed to rename your imports, which
                // can be extremely useful in case of collisions (which can happen
                // importing modules from different packages).
                .{ .name = "coma", .module = mod },
                .{ .name = "common", .module = common },
                .{ .name = "llm", .module = llm },
                .{ .name = "provider", .module = provider },
                .{ .name = "agent", .module = agent },
                .{ .name = "mcp", .module = mcp },
                .{ .name = "acp", .module = acp },
                .{ .name = "build_options", .module = build_options_mod },
            },
        }),
    });

    // This declares intent for the executable to be installed into the
    // install prefix when running `zig build` (i.e. when executing the default
    // step). By default the install prefix is `zig-out/` but can be overridden
    // by passing `--prefix` or `-p`.
    b.installArtifact(exe);

    // This creates a top level step. Top level steps have a name and can be
    // invoked by name when running `zig build` (e.g. `zig build run`).
    // This will evaluate the `run` step rather than the default step.
    // For a top level step to actually do something, it must depend on other
    // steps (e.g. a Run step, as we will see in a moment).
    const run_step = b.step("run", "Run the app");

    // This creates a RunArtifact step in the build graph. A RunArtifact step
    // invokes an executable compiled by Zig. Steps will only be executed by the
    // runner if invoked directly by the user (in the case of top level steps)
    // or if another step depends on it, so it's up to you to define when and
    // how this Run step will be executed. In our case we want to run it when
    // the user runs `zig build run`, so we create a dependency link.
    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);

    // By making the run step depend on the default step, it will be run from the
    // installation directory rather than directly from within the cache directory.
    run_cmd.step.dependOn(b.getInstallStep());

    // This allows the user to pass arguments to the application in the build
    // command itself, like this: `zig build run -- arg1 arg2 etc`
    run_cmd.addPassthruArgs();

    // Run all tests in the standard build step
    const standard_test_suites = createTestSuites(b, target, optimize, build_options_mod);
    const test_step = b.step("test", "Run tests");
    for (standard_test_suites) |suite| {
        const run = b.addRunArtifact(suite);
        test_step.dependOn(&run.step);
    }

    const coverage_step = b.step("coverage", "Generate coverage reports using kcov");
    const coverage_test_suites = createTestSuites(b, target, .ReleaseSafe, build_options_mod);
    const make_dir = b.addSystemCommand(&.{ "mkdir", "-p", "kcov-out" });

    var merge_args = b.allocator.alloc([]const u8, 3 + coverage_test_suites.len) catch @panic("OOM");
    merge_args[0] = "kcov";
    merge_args[1] = "--merge";
    merge_args[2] = "kcov-out/kcov-merged";
    for (coverage_test_suites, 0..) |_, i| {
        merge_args[3 + i] = b.fmt("kcov-out/suite_{d}", .{i});
    }
    const merge_cover = b.addSystemCommand(merge_args);

    for (coverage_test_suites, 0..) |suite, i| {
        const out_dir = b.fmt("kcov-out/suite_{d}", .{i});
        const run_cover = b.addSystemCommand(&.{
            "kcov",
            "--clean",
            "--include-path=src",
            out_dir,
        });
        run_cover.step.dependOn(&make_dir.step);
        run_cover.addArtifactArg2(suite, .{});
        merge_cover.step.dependOn(&run_cover.step);
    }

    var clean_args = b.allocator.alloc([]const u8, 2 + coverage_test_suites.len) catch @panic("OOM");
    clean_args[0] = "rm";
    clean_args[1] = "-rf";
    for (coverage_test_suites, 0..) |_, i| {
        clean_args[2 + i] = b.fmt("kcov-out/suite_{d}", .{i});
    }
    const clean_cover = b.addSystemCommand(clean_args);
    clean_cover.step.dependOn(&merge_cover.step);
    coverage_step.dependOn(&clean_cover.step);

    // Just like flags, top level steps are also listed in the `--help` menu.
    //
    // The Zig build system is entirely implemented in userland, which means
    // that it cannot hook into private compiler APIs. All compilation work
    // orchestrated by the build system will result in other Zig compiler
    // subcommands being invoked with the right flags defined. You can observe
    // these invocations when one fails (or you pass a flag to increase
    // verbosity) to validate assumptions and diagnose problems.
    //
    // Lastly, the Zig build system is relatively simple and self-contained,
    // and reading its source code will allow you to master it.
}

fn createTestSuites(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.OptimizeMode,
    build_options_mod: *std.Build.Module,
) [9]*std.Build.Step.Compile {
    const common = b.createModule(.{
        .root_source_file = b.path("src/common/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const llm = b.createModule(.{
        .root_source_file = b.path("src/llm/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const test_helper = b.addExecutable(.{
        .name = "test_helper",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/testing/test_helper.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const build_root_abs = std.Io.Dir.cwd().realPathFileAlloc(b.graph.io, ".", b.allocator) catch @panic("failed to resolve build root");
    const test_options = b.addOptions();
    test_options.addOption([]const u8, "build_root", build_root_abs);
    test_options.addOptionPath("test_helper_exe", test_helper.getEmittedBin());
    const test_options_mod = test_options.createModule();

    const testing = b.createModule(.{
        .root_source_file = b.path("src/testing/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "llm", .module = llm },
            .{ .name = "test_options", .module = test_options_mod },
        },
    });

    const provider = b.createModule(.{
        .root_source_file = b.path("src/provider/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "common", .module = common },
            .{ .name = "llm", .module = llm },
            .{ .name = "testing", .module = testing },
        },
    });

    const mcp = b.createModule(.{
        .root_source_file = b.path("src/mcp/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "common", .module = common },
            .{ .name = "llm", .module = llm },
            .{ .name = "test_options", .module = test_options_mod },
            .{ .name = "build_options", .module = build_options_mod },
        },
    });

    const agent = b.createModule(.{
        .root_source_file = b.path("src/agent/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "common", .module = common },
            .{ .name = "llm", .module = llm },
            .{ .name = "provider", .module = provider },
            .{ .name = "mcp", .module = mcp },
            .{ .name = "testing", .module = testing },
        },
    });

    const acp = b.createModule(.{
        .root_source_file = b.path("src/acp/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "common", .module = common },
            .{ .name = "agent", .module = agent },
            .{ .name = "llm", .module = llm },
            .{ .name = "testing", .module = testing },
            .{ .name = "build_options", .module = build_options_mod },
        },
    });

    const coma = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "common", .module = common },
            .{ .name = "llm", .module = llm },
            .{ .name = "provider", .module = provider },
            .{ .name = "agent", .module = agent },
            .{ .name = "mcp", .module = mcp },
            .{ .name = "acp", .module = acp },
            .{ .name = "build_options", .module = build_options_mod },
        },
    });

    const main_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "coma", .module = coma },
            .{ .name = "common", .module = common },
            .{ .name = "llm", .module = llm },
            .{ .name = "provider", .module = provider },
            .{ .name = "agent", .module = agent },
            .{ .name = "mcp", .module = mcp },
            .{ .name = "acp", .module = acp },
            .{ .name = "build_options", .module = build_options_mod },
        },
    });

    const llm_test_module = b.createModule(.{
        .root_source_file = b.path("src/llm/root.tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "llm", .module = llm },
            .{ .name = "testing", .module = testing },
        },
    });

    return .{
        b.addTest(.{ .root_module = common }),
        b.addTest(.{ .root_module = coma }),
        b.addTest(.{ .root_module = main_module }),
        b.addTest(.{ .root_module = provider }),
        b.addTest(.{ .root_module = agent }),
        b.addTest(.{ .root_module = llm_test_module }),
        b.addTest(.{ .root_module = testing }),
        b.addTest(.{ .root_module = mcp }),
        b.addTest(.{ .root_module = acp }),
    };
}
