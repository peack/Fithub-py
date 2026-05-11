# app/scripts/test_connection.py
import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '..', '.env'))

url = os.getenv("SUPABASE_URL")
key = os.getenv("SUPABASE_SERVICE_KEY")

client = create_client(url, key)

# Simple test — list tables
result = client.table("fithub_test").select("*").limit(1).execute()
print("Connection successful")
