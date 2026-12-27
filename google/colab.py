from dotenv import load_dotenv
load_dotenv()
import os

userdata = {
"OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
"SUPERJOB_KEY": os.getenv("SUPERJOB_SECRET_KEY"),
"TAVILY_KEY_NEW": os.getenv("TAVILY_KEY_NEW"),
}