import asyncio
import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Load API keys and other environment variables from the .env file.
load_dotenv()

# Create the language model that will answer the user's question.
llm = ChatGroq(model="openai/gpt-oss-20b")

# Configure MCP to start math_server.py as a separate Python process.
# Communication with this server happens through stdin and stdout.
stdio_server_params = StdioServerParameters(
    command="python",
    args=["servers/math_server.py"],
)


async def main():
    # stdio_client starts the configured server process and provides two
    # streams: read receives MCP messages, while write sends MCP messages.
    # The async with block automatically closes the connection and server when
    # execution leaves this block.
    async with stdio_client(stdio_server_params) as (read, write):
        # ClientSession manages the MCP protocol over those input/output streams.
        # It is responsible for initialization, tool discovery, and tool calls.
        async with ClientSession(read_stream=read, write_stream=write) as session:
            # Perform the MCP handshake and let the server/client exchange capabilities.
            await session.initialize()
            print("session initialized")

            # Ask the server which tools it exposes and convert those tools into
            # LangChain-compatible tools.
            tools = await load_mcp_tools(session)

            # Give the language model access to the MCP tools.
            agent = create_agent(llm, tools)

            # Invoke the agent asynchronously with a human-readable question.
            # The model may call one or more MCP tools while producing its answer.
            result = await agent.ainvoke(
                {"messages": [HumanMessage(content="What is 54 + 2 * 3?")]}
            )

            # The last message in the conversation is the agent's final response.
            print(result["messages"][-1].content)


if __name__ == "__main__":
    # asyncio.run starts the asynchronous event loop and executes main().
    asyncio.run(main())
