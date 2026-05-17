cd E:\Fithub
.\venv\Scripts\activate
pip install uvicorn
uvicorn app.api.main:app --reload

http://localhost:8000/docs
http://localhost:8000/health
