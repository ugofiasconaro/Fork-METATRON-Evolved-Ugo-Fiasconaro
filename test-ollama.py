import requests

# URL corretto per le chat/generazioni in LM Studio
url = "http://192.168.8.52:1234/v1/chat/completions"

# Struttura dati compatibile con lo standard OpenAI (usato da LM Studio)
data = {
    "model": "huihui-qwen3.5-4b-abliterated",
    "messages": [
        {
            "role": "user", 
            "content": "Test di connessione. Rispondi dicendo 'Connessione riuscita!'"
        }
    ],
    "temperature": 0.1,
    "stream": False
}

try:
    print("Invio della richiesta a LM Studio...")
    response = requests.post(url, json=data)
    
    # Solleva un errore se il server risponde con un codice di stato d'errore (es. 404, 500)
    response.raise_for_status() 
    
    # Estraiamo la risposta testuale seguendo la struttura JSON di OpenAI
    risposta_ia = response.json()['choices'][0]['message']['content']
    print("\nRisposta dall'IA:")
    print(risposta_ia)

except Exception as e:
    print(f"\nErrore di connessione o nel codice: {e}")
