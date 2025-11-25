from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import os

app = Flask(__name__)

def load_model():
    try:
        with open('models/student_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('models/preprocessor.pkl', 'rb') as f:
            preprocessor = pickle.load(f)
        print("✓ Model loaded successfully")
        return model, preprocessor
    except Exception as e:
        print(f"✗ Model loading error: {e}")
        return None, None

model, preprocessor = load_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict')
def predict_page():
    return render_template('predict.html')

@app.route('/analysis')
def analysis():
    return render_template('analysis.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        if not model or not preprocessor:
            return jsonify({'success': False, 'error': 'Model not loaded. Run train_model.py first.'})
        
        input_data = pd.DataFrame([{
            'gender': data['gender'],
            'race/ethnicity': data['ethnicity'],
            'parental level of education': data['parental_education'],
            'lunch': data['lunch'],
            'test preparation course': data['test_prep'],
            'math score': float(data['math_score']),
            'reading score': float(data['reading_score'])
        }])
        
        input_processed = preprocessor.transform(input_data)
        prediction = model.predict(input_processed)[0]
        predicted_score = float(prediction)
        
        avg_score = (float(data['math_score']) + float(data['reading_score']) + predicted_score) / 3
        
        def get_category(score):
            if score >= 80: return 'Excellent'
            elif score >= 70: return 'Good'
            elif score >= 60: return 'Average'
            elif score >= 50: return 'Below Average'
            else: return 'Needs Improvement'
        
        return jsonify({
            'success': True,
            'predicted_writing_score': round(predicted_score, 2),
            'average_score': round(avg_score, 2),
            'performance_category': get_category(avg_score),
            'confidence': round(min(100, max(0, 100 - abs(predicted_score - avg_score) * 2)), 2)
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/student_performance', methods=['POST'])
def student_performance():
    try:
        data = request.get_json()
        
        student_info = {
            'name': data.get('name', 'Student'),
            'gender': data['gender'],
            'ethnicity': data['ethnicity'],
            'parental_education': data['parental_education'],
            'lunch': data['lunch'],
            'test_prep': data['test_prep']
        }
        
        current_scores = {
            'math': int(data['math_score']),
            'reading': int(data['reading_score']),
            'writing': int(data['writing_score'])
        }
        
        # Generate history
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
        history = []
        for i, month in enumerate(months):
            progress = (i + 1) / len(months)
            history.append({
                'month': month,
                'math': max(0, min(100, int(current_scores['math'] * (0.7 + 0.3 * progress) + np.random.randint(-5, 5)))),
                'reading': max(0, min(100, int(current_scores['reading'] * (0.7 + 0.3 * progress) + np.random.randint(-5, 5)))),
                'writing': max(0, min(100, int(current_scores['writing'] * (0.7 + 0.3 * progress) + np.random.randint(-5, 5))))
            })
        
        # Statistics
        score_list = list(current_scores.values())
        avg_score = np.mean(score_list)
        
        def get_category(score):
            if score >= 80: return 'Excellent'
            elif score >= 70: return 'Good'
            elif score >= 60: return 'Average'
            elif score >= 50: return 'Below Average'
            else: return 'Needs Improvement'
        
        strengths = [max(current_scores, key=current_scores.get).capitalize()]
        if student_info['test_prep'] == 'completed':
            strengths.append('Completed test preparation')
        
        recommendations = []
        if current_scores['math'] < 60:
            recommendations.append('Focus on improving math fundamentals')
        if current_scores['reading'] < 60:
            recommendations.append('Increase reading practice')
        if current_scores['writing'] < 60:
            recommendations.append('Work on writing skills')
        if student_info['test_prep'] == 'none':
            recommendations.append('Consider test preparation course')
        if not recommendations:
            recommendations = ['Maintain excellent performance', 'Consider advanced coursework']
        
        statistics = {
            'average': round(avg_score, 2),
            'highest': int(max(score_list)),
            'lowest': int(min(score_list)),
            'performance_category': get_category(avg_score),
            'strengths': strengths,
            'recommendations': recommendations
        }
        
        return jsonify({
            'success': True,
            'student_info': student_info,
            'current_scores': current_scores,
            'history': history,
            'statistics': statistics
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    if not os.path.exists('models/student_model.pkl'):
        print("\n⚠️  Run 'python train_model.py' first!\n")
    app.run(debug=True, port=5000)
