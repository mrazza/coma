# COMA: Comptime Agent

An LLM agent architecture written entirely in native Zig.

![screenshot](shot.png)

## The 'Why'

First and foremost, this project was built as a hands-on way to learn Zig. I wanted a project where I couldn't just slide by on basic syntax but also wasn't so complex it would take forever to get working. Building an LLM agent framework fit the bill. An agent has to deal with nested dynamic JSON, HTTP connections, and complex memory lifetimes—forcing me to jump straight into the deep end of how Zig handles memory and compile-time evaluation.

Sure, writing LLM agent loops is a solved problem and it's completely unnecessary to do this in Zig... but it was fun to figure out and it runs incredibly fast.

## Core Features

- **Type-safe Comptime Tool Registration**: Register standard Zig functions as agent tools. The compiler checks that your function parameters match the tool's descriptor structure using Zig's compile-time reflection.
- **ACP Server Integration**: Built-in JSON-RPC stdio server supporting the Agent Connection Protocol (ACP) for external client/IDE integration (`--acp`).
- **Context-Aware Tools & State Management**: Support for stateful tools with intrusive VTables (`Tool.wrapExecute`), session state tracking, and dynamic context injections across turns.
- **Built-in Agent Tools**: Standardized built-in tools (such as `agent.Tool.BuiltIn.Todo` for planning and tracking multi-step execution, and `agent.Tool.BuiltIn.Shell` for executing shell commands with multi-shell support: `sh`, `bash`, `zsh`, `cmd`, `powershell`, `pwsh`, and host `default`).
- **Incremental Streaming & Response Accumulator**: Built-in support for streaming model responses chunk-by-chunk with ANSI terminal markdown formatting.
- **Asynchronous & Concurrent Tool Execution**: Built on top of Zig's native non-blocking I/O event loop (`std.Io`). Tools run concurrently via `Io.Select`.
- **Async Zero-Dependency HTTP Client**: Direct communication with LLM backends asynchronously using Zig's native `std.http.Client`.
- **Explicit Memory Control**: Everything uses Zig's explicit allocator pattern with minimal memory footprint (~5MB overhead).

## Tool Registration Example

COMA uses Zig's `comptime` capabilities to make tool registration type-safe and boilerplate-free:

```zig
// Define a standard Zig function
fn getWeather(allocator: std.mem.Allocator, zip_code: i64) ![]const u8 {
    return try std.fmt.allocPrint(allocator, "Weather in {d}: Sunny, 72°F", .{zip_code});
}

// Register it with the Agent
const weather_tool = Tool.fromFn(.{
    .name = "get_weather",
    .description = "Get the current weather for a given zip code.",
    .parameters = &.{
        .{
            .name = "zip_code",
            .type = .integer,
            .required = true,
            .description = "The 5-digit zip code.",
        },
    },
}, getWeather);
```

You can also create stateful tools using `Tool.wrapExecute` and `Tool.VTable` or include built-in tools like `agent.Tool.BuiltIn.Todo` and `agent.Tool.BuiltIn.Shell.default`.

## Library Usage

To use COMA in your own project, initialize a provider and the agent loop:

```zig
var http_client: std.http.Client = .{ .allocator = allocator, .io = io };
var gemini_client = try provider.Gemini.init(allocator, &http_client, api_key);
const client = gemini_client.provider();

const tools = [_]*const Tool{
    &weather_tool,
    &agent.Tool.BuiltIn.Todo,
    &agent.Tool.BuiltIn.Shell.default,
};

const session_config: types.SessionConfig = .{
    .model = selected_model,
    .system_prompt = "You are a helpful assistant.",
    .tools = &tools,
};

var session = try Session.init(allocator, io, client, session_config);
defer session.deinit();

var result = try session.executeTurn(.{ .prompt = "What is the weather in 90210?" });
defer result.deinit();
```

## Project Structure

- `src/acp/`: Implementation of the Agent Client Protocol (ACP) JSON-RPC server and session storage.
- `src/agent/`: Core agent loop, session state management, tool execution, MCP tool integration, and built-in tools (`Todo`, `Shell`).
- `src/common/`: Shared utilities for JSON/JSON-RPC, SSE streaming, HTTP, filesystem paths, temporary file tracking, and UTF-8 sanitization.
- `src/llm/`: Generic LLM provider interfaces and message schemas.
- `src/mcp/`: Model Context Protocol (MCP) client, JSON schema resolver, and stdio / Streamable HTTP transports.
- `src/provider/`: Concrete implementations for LLM services (e.g., Google Gemini).
- `src/testing/`: Mocks and utilities for testing without network calls.
- `src/MarkdownRendering.zig`: Dedicated module for ANSI-formatted streaming markdown output in the terminal.
- `src/cli.zig`: CLI flag parsing, `.env` / environment configuration resolution, model matching, and REPL slash commands.
- `src/main.zig`: CLI entry point, supporting interactive chat, model listing, and ACP server mode.
- `src/root.zig`: Library package root module (exposes `version`).

## Setup

COMA is tested and built with **Zig 0.17.1**.

### 1. Configure API Key & Model
Get an API key from Google AI Studio and choose a Gemini model. You can set them in your environment:

```bash
export GEMINI_API_KEY="your-api-key"
export COMA_MODEL="gemini-2.5-flash"
```

Or create a `.env` file in the working directory (used as a fallback behind CLI flags and environment variables):

```bash
GEMINI_API_KEY="your-api-key"
COMA_MODEL="gemini-2.5-flash"
```

To see which models are available for your API key:

```bash
zig build run -- --list-models
```

### 2. Run the Interactive Chat
To build and start the CLI agent interface (pass `--model` or set `COMA_MODEL`):

```bash
zig build run -- --model gemini-2.5-flash
```

Inside the interactive chat, use `/help` for available commands or `/exit` / `/quit` (or `Ctrl+D`) to quit.

### 3. Run as an ACP Server
To run COMA as an ACP server over stdio for external client integrations:

```bash
zig build run -- --acp --model gemini-2.5-flash
```

You can test the ACP server with [coma-acp-repl](https://github.com/mrazza/coma-acp-repl).

### 4. CLI Options & Environment Variables

Configuration precedence is **CLI flag > environment variable > `.env` file > built-in default**.

| CLI Flag | Environment Variable | Description | Default |
|---|---|---|---|
| `-m`, `--model <id>` | `COMA_MODEL` | Model ID or display name (validated via provider; required for chat & ACP) | None |
| `--acp` (or `acp`) | — | Run as an ACP JSON-RPC server over stdio | Interactive chat |
| `--list-models` | — | List available models from the provider and exit | — |
| `--system-prompt <text>` | `COMA_SYSTEM_PROMPT` | Override the default system prompt inline | Built-in general prompt |
| `--system-prompt-file <path>` | `COMA_SYSTEM_PROMPT_FILE` | Override the default system prompt from a file | Built-in general prompt |
| `--shell <choice>` | `COMA_SHELL` | Built-in shell tool: `default`, `sh`, `bash`, `zsh`, `cmd`, `powershell`, `pwsh`, `none` | `default` |
| `--no-todo` | `COMA_NO_TODO` | Disable the built-in `write_todo` tool (`1`/`true`/`yes`) | Enabled |
| `-V`, `--version` | — | Print the COMA version and exit | — |
| `-h`, `--help` | — | Show CLI usage and exit | — |
| — | `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Google Gemini API key | None |

### 5. Run the Test Suite & Coverage
To compile and execute all tests:

```bash
zig build test
```

To generate a test coverage report (requires `kcov`):

```bash
zig build coverage
```

## The Roadmap / Future Plans

- [x] **ACP Server Integration**: Build an ACP server into the agent for external client control.
- [ ] **Agents.md / SKILLS**: Define agent behaviors in Markdown files and load them into context automatically.
- [ ] **More Providers**: Support for Anthropic, OpenAI, Ollama, etc.
- [ ] **Vector DB Client**: Persistent long-term memory.

## License

Distributed under the Apache License 2.0. See `LICENSE` for more information.
