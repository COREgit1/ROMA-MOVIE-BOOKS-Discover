from flask import Flask, render_template, request, jsonify
from roma_runner import ROMAOrchestrator
import markdown

app = Flask(__name__)
orchestrator = ROMAOrchestrator()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.get_json()
    query = data.get('query', '').strip()
    
    if not query:
        return jsonify({'error': 'Please enter a topic'}), 400
    
    result = orchestrator.run(query)
    
    if isinstance(result, dict):
        text = result.get('text', 'Sorry, could not produce recommendations.')
        html = markdown.markdown(text)
        return jsonify({'html': html, 'text': text})
    else:
        return jsonify({'text': str(result)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
