
from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load FAQs
faq_df = pd.read_csv('faqs.csv')
questions = faq_df['Question'].astype(str).tolist()
answers = faq_df['Answer'].astype(str).tolist()

vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,2))
question_tfidf = vectorizer.fit_transform(questions)

def find_best_faq(user_text):
    if not user_text.strip():
        return None, 0.0
    user_vec = vectorizer.transform([user_text])
    sims = cosine_similarity(user_vec, question_tfidf).flatten()
    best_idx = sims.argmax()
    return best_idx, sims[best_idx]

@app.route('/api/query', methods=['POST'])
def api_query():
    user_q = request.json.get('query','')
    idx, score = find_best_faq(user_q)
    if idx is None or score < 0.35:
        return jsonify({'found': False, 'answer': "Sorry, I couldn't find a good match. Contact HR at hr@example.com"})
    return jsonify({'found': True, 'answer': answers[idx], 'question': questions[idx], 'score': float(score)})

@app.route('/')
def index():
    return '''
    <!doctype html>
    <html>
    <head><title>HR FAQ Chatbot</title></head>
    <body>
    <h2>HR FAQ Chatbot</h2>
    <input id="q" type="text" placeholder="Ask a question..."/>
    <button onclick="ask()">Ask</button>
    <div id="chat"></div>
    <script>
    async function ask(){
      let q=document.getElementById('q').value;
      document.getElementById('chat').innerHTML += "<p><b>You:</b> "+q+"</p>";
      let r=await fetch('/api/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q})});
      let data=await r.json();
      document.getElementById('chat').innerHTML += "<p><b>Bot:</b> "+data.answer+"</p>";
    }
    </script>
    </body>
    </html>
    '''

# Run with ngrok
from flask_ngrok import run_with_ngrok
run_with_ngrok(app)

if __name__ == '__main__':
    app.run()
