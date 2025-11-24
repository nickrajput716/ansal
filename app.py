from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import json

app = Flask(__name__)

# Load the trained model and preprocessor
def load_model():
    try:
        with open('models/student_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('models/preprocessor.pkl', 'rb') as f:
            preprocessor = pickle.load(f)
        return model, preprocessor
    except:
        return None, None

model, preprocessor = load_model()

# Load dataset
def load_data():
    try:
        df = pd.read_csv('data/StudentsPerformance.csv')
        return df
    except:
        return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analysis')
def analysis():
    return render_template('analysis.html')

@app.route('/predict')
def predict_page():
    return render_template('predict.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Create input dataframe
        input_data = pd.DataFrame([{
            'gender': data['gender'],
            'race/ethnicity': data['ethnicity'],
            'parental level of education': data['parental_education'],
            'lunch': data['lunch'],
            'test preparation course': data['test_prep'],
            'math score': float(data['math_score']),
            'reading score': float(data['reading_score'])
        }])
        
        # Preprocess and predict
        if model and preprocessor:
            input_processed = preprocessor.transform(input_data)
            prediction = model.predict(input_processed)[0]
            
            # Convert prediction to numeric
            predicted_score = float(prediction)
            
            # Calculate performance category based on all three scores
            avg_score = (float(data['math_score']) + float(data['reading_score']) + predicted_score) / 3
            
            # Calculate confidence based on prediction range
            confidence = min(100, max(0, 100 - abs(predicted_score - avg_score) * 2))
            
            return jsonify({
                'success': True,
                'predicted_writing_score': round(predicted_score, 2),
                'confidence': round(confidence, 2),
                'performance_category': get_performance_category(avg_score),
                'average_score': round(avg_score, 2)
            })
        else:
            return jsonify({'success': False, 'error': 'Model not loaded'})
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/student_performance', methods=['POST'])
def student_performance():
    try:
        data = request.json
        
        # Use user-provided information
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
        
        # Generate historical performance based on current scores
        history = generate_student_history_from_scores(current_scores)
        
        # Calculate statistics
        statistics = calculate_statistics_from_scores(current_scores, student_info)
        
        return jsonify({
            'success': True,
            'student_info': student_info,
            'current_scores': current_scores,
            'history': history,
            'statistics': statistics
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/dataset_stats')
def dataset_stats():
    try:
        df = load_data()
        if df is None:
            return jsonify({'success': False, 'error': 'Data not loaded'})
        
        stats = {
            'total_students': len(df),
            'average_scores': {
                'math': round(df['math score'].mean(), 2),
                'reading': round(df['reading score'].mean(), 2),
                'writing': round(df['writing score'].mean(), 2)
            },
            'gender_distribution': df['gender'].value_counts().to_dict(),
            'test_prep_distribution': df['test preparation course'].value_counts().to_dict(),
            'performance_by_gender': {
                'male': {
                    'math': round(df[df['gender'] == 'male']['math score'].mean(), 2),
                    'reading': round(df[df['gender'] == 'male']['reading score'].mean(), 2),
                    'writing': round(df[df['gender'] == 'male']['writing score'].mean(), 2)
                },
                'female': {
                    'math': round(df[df['gender'] == 'female']['math score'].mean(), 2),
                    'reading': round(df[df['gender'] == 'female']['reading score'].mean(), 2),
                    'writing': round(df[df['gender'] == 'female']['writing score'].mean(), 2)
                }
            },
            'score_distribution': {
                'math': df['math score'].value_counts().sort_index().to_dict(),
                'reading': df['reading score'].value_counts().sort_index().to_dict(),
                'writing': df['writing score'].value_counts().sort_index().to_dict()
            }
        }
        
        return jsonify({'success': True, 'stats': stats})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

def get_performance_category(score):
    if score >= 80:
        return 'Excellent'
    elif score >= 70:
        return 'Good'
    elif score >= 60:
        return 'Average'
    elif score >= 50:
        return 'Below Average'
    else:
        return 'Needs Improvement'

def generate_student_history(student_data):
    """Generate simulated historical performance data"""
    current_math = student_data['math score']
    current_reading = student_data['reading score']
    current_writing = student_data['writing score']
    
    # Generate 6 months of history
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
    history = []
    
    for i, month in enumerate(months):
        progress = (i + 1) / len(months)
        math_score = int(current_math * (0.7 + 0.3 * progress) + np.random.randint(-5, 5))
        reading_score = int(current_reading * (0.7 + 0.3 * progress) + np.random.randint(-5, 5))
        writing_score = int(current_writing * (0.7 + 0.3 * progress) + np.random.randint(-5, 5))
        
        history.append({
            'month': month,
            'math': max(0, min(100, math_score)),
            'reading': max(0, min(100, reading_score)),
            'writing': max(0, min(100, writing_score))
        })
    
    return history

def generate_student_history_from_scores(scores):
    """Generate simulated historical performance data from score dict"""
    current_math = scores['math']
    current_reading = scores['reading']
    current_writing = scores['writing']
    
    # Generate 6 months of history
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
    history = []
    
    for i, month in enumerate(months):
        progress = (i + 1) / len(months)
        math_score = int(current_math * (0.7 + 0.3 * progress) + np.random.randint(-5, 5))
        reading_score = int(current_reading * (0.7 + 0.3 * progress) + np.random.randint(-5, 5))
        writing_score = int(current_writing * (0.7 + 0.3 * progress) + np.random.randint(-5, 5))
        
        history.append({
            'month': month,
            'math': max(0, min(100, math_score)),
            'reading': max(0, min(100, reading_score)),
            'writing': max(0, min(100, writing_score))
        })
    
    return history

def calculate_statistics(student_data):
    """Calculate student statistics"""
    scores = [
        student_data['math score'],
        student_data['reading score'],
        student_data['writing score']
    ]
    
    avg_score = np.mean(scores)
    
    return {
        'average': round(avg_score, 2),
        'highest': int(max(scores)),
        'lowest': int(min(scores)),
        'performance_category': get_performance_category(avg_score),
        'strengths': get_strengths(student_data),
        'recommendations': get_recommendations(student_data)
    }

def calculate_statistics_from_scores(scores, student_info):
    """Calculate student statistics from scores dict"""
    score_list = [
        scores['math'],
        scores['reading'],
        scores['writing']
    ]
    
    avg_score = np.mean(score_list)
    
    # Determine strengths
    strengths = []
    score_names = {'math': scores['math'], 'reading': scores['reading'], 'writing': scores['writing']}
    max_subject = max(score_names, key=score_names.get)
    strengths.append(max_subject.capitalize())
    if student_info['test_prep'] == 'completed':
        strengths.append('Completed test preparation')
    else:
        strengths.append('Self-motivated learner')
    
    # Generate recommendations
    recommendations = []
    if scores['math'] < 60:
        recommendations.append('Focus on improving math fundamentals')
    if scores['reading'] < 60:
        recommendations.append('Increase reading practice and comprehension')
    if scores['writing'] < 60:
        recommendations.append('Work on writing skills and grammar')
    if student_info['test_prep'] == 'none':
        recommendations.append('Consider enrolling in test preparation course')
    
    if not recommendations:
        recommendations.append('Maintain excellent performance')
        recommendations.append('Consider advanced coursework')
    
    return {
        'average': round(avg_score, 2),
        'highest': int(max(score_list)),
        'lowest': int(min(score_list)),
        'performance_category': get_performance_category(avg_score),
        'strengths': strengths,
        'recommendations': recommendations
    }

def get_strengths(student_data):
    """Identify student strengths"""
    scores = {
        'Math': student_data['math score'],
        'Reading': student_data['reading score'],
        'Writing': student_data['writing score']
    }
    
    max_subject = max(scores, key=scores.get)
    return [max_subject, 'Consistent attendance' if student_data['test preparation course'] == 'completed' else 'Self-motivated']

def get_recommendations(student_data):
    """Generate recommendations"""
    recommendations = []
    
    if student_data['math score'] < 60:
        recommendations.append('Focus on improving math fundamentals')
    if student_data['reading score'] < 60:
        recommendations.append('Increase reading practice and comprehension')
    if student_data['writing score'] < 60:
        recommendations.append('Work on writing skills and grammar')
    if student_data['test preparation course'] == 'none':
        recommendations.append('Consider enrolling in test preparation course')
    
    if not recommendations:
        recommendations.append('Maintain excellent performance')
        recommendations.append('Consider advanced coursework')
    
    return recommendations

if __name__ == '__main__':
    app.run(debug=True, port=5000)