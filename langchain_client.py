import asyncio

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq
from langchain.agents import create_agent

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b")


async def main():
    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python",
                "args": ["servers/math_server.py"],
                "transport": "stdio",
            },
            "weather": {
                "url": "http://localhost:8000/sse",
                "transport": "sse",
            },
        }
    )
    tools = await client.get_tools()
    agent = create_agent(llm, tools)
    result = await agent.ainvoke({"messages": "What is square of 2 ?"})
    # result = await agent.ainvoke(
    #     {"messages": "What is the weather in Mumbai? Provide me the exact temperarure"}
    # )

    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
