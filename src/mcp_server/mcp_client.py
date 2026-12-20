import asyncio
from contextlib import AsyncExitStack

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


class MCPClient:
    def __init__(self):
        self.exit_stack = AsyncExitStack()
        self.session = None

    async def get_tools_list(self):
        tools_resp = await self.session.list_tools()
        return tools_resp

    async def call_mcp_tool(self, name, arguments):
        result = await self.session.call_tool(name, arguments=arguments)
        return result.content

async def main():
    mcp_server_host = "127.0.0.1"
    mcp_server_port = 8801
    mcp_server_addr = (
        'http://' + str(mcp_server_host) + ':' + str(mcp_server_port) + '/mcp'
    )
    mcp_client = MCPClient()
    async with streamable_http_client(mcp_server_addr) as (read_stream, write_stream, _):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("Tools:", [t.name for t in tools.tools])
            result = await session.call_tool(
                "search_vacancies",
                {"keyword": "Python", "no_agreement": 1, 'limit': 300}
            )
            print(result.content[0].text)

import aiohttp, os
from dotenv import load_dotenv
load_dotenv()

# async def debug_superjob():
#     key = os.getenv("SUPERJOB_SECRET_KEY")
#     async with aiohttp.ClientSession() as s:
#         async with s.get(
#             "https://api.superjob.ru/2.0/vacancies/",
#             params={"keyword": "Java разработчик", "no_agreement": 1, 'limit': 300},
#             headers={"X-Api-App-Id": key},
#         ) as r:
#             data = await r.json()
#     objs = data.get("objects", [])
#     print(f"total: {data.get('total')}, objects: {len(objs)}")
#     if objs:
#         v = objs[0]
#         print(v)



async def main2():
    # key = os.environ["SUPERJOB_SECRET_KEY"]
    await debug_superjob()

if __name__ == "__main__":
    asyncio.run(main())