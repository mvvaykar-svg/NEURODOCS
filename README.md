# NeuroDocs AI

An AI study buddy for students. Chat with an LLM, or switch to **RAG mode** and chat with your own PDF notes with page citations.

## Features
- **LLM / RAG switch** with a cinematic mode-change animation
- **Live RAG pipeline** (PDF > Search > LLM > Answer) and **page citations** on every PDF answer
- **Smart Quiz**: AI writes MCQs, you answer in the app, get scored, earn XP
- **3D Flip Cards**: AI flashcards you tap to flip and track
- **Focus Timer**: Pomodoro ring that gives XP
- **Student Mark Analyser**: pie, bar, scored-vs-lost and progress charts, grade and insights
- 20+ study and career tools with search and categories
- Voice input and voice answers in **English, Hindi and Marathi**
- XP, levels, badges, daily challenge, chat memory, download notes

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Add `GROQ_API_KEY` in Streamlit secrets.

## Stack
Streamlit, Groq (GPT-OSS + Whisper), LangChain, FAISS, sentence-transformers, gTTS, Altair

Made by Viraj , D.R High School, Nandurbar.
