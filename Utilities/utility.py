

def ask_local_llama(llama_chatbot,  user_prompt: str) -> str:
    return llama_chatbot.invoke(user_prompt).content

def ask_open_ai(open_ai_chatbot,  user_prompt: str) -> str:
        
    response = open_ai_chatbot.chat.completions.create(
        model="gpt-4o-mini",  # Fast and cost-effective for general chat
        messages=[{"role": "user", "content": user_prompt}],
        temperature=0.7
    )
    return response.choices[0].message.content