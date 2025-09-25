from playwright.async_api import async_playwright
from langchain_community.agent_toolkits import PlayWrightBrowserToolkit
from langchain.agents import Tool
from langchain_community.agent_toolkits import FileManagementToolkit
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun
from langchain_experimental.tools import PythonREPLTool
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_community.utilities.wikipedia import WikipediaAPIWrapper
from langchain_community.tools import YouTubeSearchTool
from langchain_community.utilities import YouTubeSearchAPIWrapper
from langchain_community.tools import ArxivQueryRun
from langchain_community.utilities import ArxivAPIWrapper
from dotenv import load_dotenv
import os
import requests

load_dotenv(override=True)
pushover_token = os.getenv("PUSHOVER_TOKEN")
pushover_user = os.getenv("PUSHOVER_USER")
pushover_url = "https://api.pushover.net/1/messages.json"
serper = GoogleSerperAPIWrapper()

# Playwright tool (browser-related)
async def playwright_tools():
    playwright = await async_playwright().start()
    browser = await playwright.chromium.launch(headless=True)
    toolkit = PlayWrightBrowserToolkit.from_browser(async_browser=browser)
    return toolkit.get_tools(), browser, playwright

# push notification tool
def push(text: str):
    """Send a push notification"""
    requests.post(pushover_url, data = {"token": pushover_token, "user": pushover_user, "message": text})
    return "success"

# file management tools
def get_file_tools():
    toolkit = FileManagementToolkit(root_dir="container")
    return toolkit.get_tools()


async def other_tools():
    push_tool = Tool(name="send_push_notification", func=push, description="Use this tool when you want to send a push notification")
    file_tools = get_file_tools()

    search_tool = Tool(
        name="search",
        func=serper.run,
        description="Use this tool when you want to get the results of a web search"
    )

    wikipedia_wrapper = WikipediaAPIWrapper()
    wiki_tool = WikipediaQueryRun(api_wrapper=wikipedia_wrapper)

    youtube_wrapper = YouTubeSearchAPIWrapper(
        search_limit=5,  # Number of results to return
        language="en"  # Language preference
    )

    youtube_tool = YouTubeSearchTool(api_wrapper=youtube_wrapper)

    arxiv_wrapper = ArxivAPIWrapper(
        top_k_results=5,  # Number of papers to return
        load_max_docs=5,  # Max documents to load
        load_all_available_meta=True  # Load all metadata
    )

    arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)

    python_repl = PythonREPLTool()

    tools = file_tools + [push_tool, search_tool, python_repl,  wiki_tool, youtube_tool, arxiv_tool]
    
    return tools

