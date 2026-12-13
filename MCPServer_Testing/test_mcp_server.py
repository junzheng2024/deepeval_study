import asyncio
import json
from dotenv import load_dotenv
from openai import AsyncOpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from deepeval import evaluate
from deepeval.metrics import MCPUseMetric
from deepeval.test_case import LLMTestCase, MCPServer as DeepEvalMCPServer, MCPToolCall

load_dotenv()
client = AsyncOpenAI()


async def run_mcp_workflow(query: str):

    # Configures how to launch your local MCP server as a background subprocess
    server_params = StdioServerParameters(command="python", args=["weather_server.py"])

    # Starts that subprocess and opens two asynchronous pipes (read and write) for JSON-RPC communication over standard input/output.
    async with stdio_client(server_params) as (read, write):
        # Wraps the raw pipes in a structured MCP client session and performs the initial handshake so the client and server agree on protocol capabilities.
        async with ClientSession(read, write) as session:
            await session.initialize()

            # Discover tools from the MCP v2 server (all functions decorated with @mcp.tool())
            tools_resp = await session.list_tools()

            # Stores the server's name and full list of available tools in a format DeepEval understands, 
            # allowing MCPUseMetric to later check if the LLM picked the right tool out of all available options
            mcp_server = DeepEvalMCPServer(
                server_name="WeatherServer",
                available_tools=tools_resp.tools,
            )

            # In MCP SDK v2, inputSchema was renamed to snake_case: input_schema
            # Concert MCP's Tool objects into OpenAI's JSON function-calling format
            oai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                }
                for t in tools_resp.tools
            ]

            # Ask LLM to decide on tool usage
            # Send the user's question (query) along with the available oai_tools to gpt-4o-mini
            messages = [{"role": "user", "content": query}]
            first_resp = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=oai_tools,
            )
            # Appends assistant_msg to messages so the conversation history stays valid for the next OpenAI API call
            assistant_msg = first_resp.choices[0].message
            messages.append(assistant_msg)

            # Safely handles cases where the LLM requests zero, one, or multiple tools in parallel
            # LLM model can tell which tools to call, but LLM can't call tools directly
            called_tools = []
            for tc in assistant_msg.tool_calls or []:
                parsed_args = json.loads(tc.function.arguments)
                #  Parses the LLM's JSON argument string into a Python dictionary and forwards the actual tool execution request over stdio to weather_server.py
                tool_out = await session.call_tool(tc.function.name, parsed_args)

                #  Records the exact tool name, input arguments, and server output for DeepEval's evaluation phase
                called_tools.append(
                    MCPToolCall(
                        name=tc.function.name,
                        args=parsed_args,
                        result=tool_out,
                    )
                )

                # Feeds the tool's output back into the chat history, linking it via tool_call_id so OpenAI knows which request produced which result.
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": str(tool_out.content),
                    }
                )
            # Calls gpt-4o-mini a second time with the full conversation—including the tool results—so it can synthesize a natural-language answer for the user
            final_resp = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
            )

            # Returns a 3-tuple containing everything LLMTestCase needs: the final text answer (actual_output), 
            # the server definition (mcp_servers), and the execution trace (mcp_tools_called)
            return final_resp.choices[0].message.content, mcp_server, called_tools


def test_mcp_weather_server():
    
    user_query = "What is the weather in Melbourne right now?"
    answer, mcp_server, called_tools = asyncio.run(run_mcp_workflow(user_query))

    case = LLMTestCase(
        input=user_query,
        actual_output=answer,
        mcp_servers=[mcp_server],
        mcp_tools_called=called_tools,
    )

    metric = MCPUseMetric(threshold=0.7, model="gpt-4o-mini")
    results = evaluate(test_cases=[case], metrics=[metric])
    assert results.test_results[0].success