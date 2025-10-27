from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import pandas as pd
import os
import json
from openai import OpenAI
import io
from datetime import datetime

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Store processing state
processing_state = {}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not file.filename.endswith('.csv'):
        return jsonify({'error': 'Only CSV files are allowed'}), 400
    
    try:
        # Read CSV
        df = pd.read_csv(file)
        columns = df.columns.tolist()
        
        # Generate session ID
        session_id = datetime.now().strftime('%Y%m%d%H%M%S')
        
        # Save original data
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'{session_id}.csv')
        df.to_csv(filepath, index=False)
        
        # Store in processing state
        processing_state[session_id] = {
            'filepath': filepath,
            'total_rows': len(df),
            'processed_rows': 0,
            'paused': False,
            'data': df.to_dict('records')
        }
        
        return jsonify({
            'session_id': session_id,
            'columns': columns,
            'row_count': len(df)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/process', methods=['POST'])
def process_data():
    data = request.json
    session_id = data.get('session_id')
    selected_columns = data.get('selected_columns', [])
    custom_prompt = data.get('custom_prompt', '')
    api_key = data.get('api_key')
    start_index = data.get('start_index', 0)
    
    if not session_id or session_id not in processing_state:
        return jsonify({'error': 'Invalid session'}), 400
    
    if not selected_columns:
        return jsonify({'error': 'No columns selected'}), 400
    
    if not api_key:
        return jsonify({'error': 'OpenAI API key required'}), 400
    
    try:
        state = processing_state[session_id]
        
        # Check if paused
        if state['paused']:
            return jsonify({'paused': True})
        
        # Get the row to process
        if start_index >= state['total_rows']:
            return jsonify({'completed': True})
        
        row_data = state['data'][start_index]
        
        # Build context from selected columns
        context_parts = []
        for col in selected_columns:
            if col in row_data and pd.notna(row_data[col]):
                context_parts.append(f"{col}: {row_data[col]}")
        
        context = "\n".join(context_parts)
        
        # Build prompt
        if custom_prompt:
            prompt = f"{custom_prompt}\n\nProduct Information:\n{context}"
        else:
            prompt = f"Generate relevant keywords and tags for the following product. Return only a comma-separated list of keywords and tags.\n\nProduct Information:\n{context}"
        
        # Call OpenAI
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that generates relevant keywords and tags for products. Return only comma-separated keywords."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=200
        )
        
        ai_tags = response.choices[0].message.content.strip()
        
        # Update the row with AI tags
        state['data'][start_index]['ai_tags'] = ai_tags
        state['processed_rows'] = start_index + 1
        
        return jsonify({
            'success': True,
            'processed': start_index + 1,
            'total': state['total_rows'],
            'ai_tags': ai_tags
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/pause', methods=['POST'])
def pause_processing():
    data = request.json
    session_id = data.get('session_id')
    
    if session_id in processing_state:
        processing_state[session_id]['paused'] = True
        return jsonify({'success': True})
    
    return jsonify({'error': 'Invalid session'}), 400

@app.route('/resume', methods=['POST'])
def resume_processing():
    data = request.json
    session_id = data.get('session_id')
    
    if session_id in processing_state:
        processing_state[session_id]['paused'] = False
        return jsonify({'success': True})
    
    return jsonify({'error': 'Invalid session'}), 400

@app.route('/download/<session_id>')
def download_file(session_id):
    if session_id not in processing_state:
        return jsonify({'error': 'Invalid session'}), 400
    
    try:
        state = processing_state[session_id]
        df = pd.DataFrame(state['data'])
        
        # Create CSV in memory
        output = io.BytesIO()
        df.to_csv(output, index=False)
        output.seek(0)
        
        return send_file(
            output,
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'tagged_products_{session_id}.csv'
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Create templates folder if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    # Create the HTML template
    html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Tag Generator</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1000px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        
        .header p {
            opacity: 0.9;
            font-size: 1.1em;
        }
        
        .content {
            padding: 40px;
        }
        
        .step {
            margin-bottom: 30px;
            padding: 25px;
            background: #f8f9fa;
            border-radius: 12px;
            border-left: 4px solid #667eea;
        }
        
        .step-title {
            font-size: 1.3em;
            font-weight: 600;
            margin-bottom: 15px;
            color: #333;
        }
        
        .step-number {
            display: inline-block;
            background: #667eea;
            color: white;
            width: 30px;
            height: 30px;
            border-radius: 50%;
            text-align: center;
            line-height: 30px;
            margin-right: 10px;
            font-weight: bold;
        }
        
        input[type="file"],
        input[type="password"],
        textarea {
            width: 100%;
            padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 1em;
            transition: border-color 0.3s;
        }
        
        input[type="file"]:focus,
        input[type="password"]:focus,
        textarea:focus {
            outline: none;
            border-color: #667eea;
        }
        
        textarea {
            resize: vertical;
            min-height: 100px;
            font-family: inherit;
        }
        
        .btn {
            padding: 12px 30px;
            border: none;
            border-radius: 8px;
            font-size: 1em;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
            margin-right: 10px;
            margin-top: 10px;
        }
        
        .btn-primary {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        
        .btn-primary:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        
        .btn-secondary {
            background: #6c757d;
            color: white;
        }
        
        .btn-success {
            background: #28a745;
            color: white;
        }
        
        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none !important;
        }
        
        .column-list {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 10px;
            margin-top: 15px;
        }
        
        .column-item {
            display: flex;
            align-items: center;
            padding: 10px;
            background: white;
            border-radius: 6px;
            border: 1px solid #e0e0e0;
        }
        
        .column-item input[type="checkbox"] {
            margin-right: 10px;
            width: 18px;
            height: 18px;
            cursor: pointer;
        }
        
        .column-item label {
            cursor: pointer;
            flex: 1;
        }
        
        .progress-container {
            margin-top: 20px;
            display: none;
        }
        
        .progress-bar {
            width: 100%;
            height: 30px;
            background: #e0e0e0;
            border-radius: 15px;
            overflow: hidden;
            position: relative;
        }
        
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            transition: width 0.3s;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: 600;
        }
        
        .status {
            margin-top: 15px;
            padding: 15px;
            border-radius: 8px;
            display: none;
        }
        
        .status.success {
            background: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }
        
        .status.error {
            background: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }
        
        .status.info {
            background: #d1ecf1;
            color: #0c5460;
            border: 1px solid #bee5eb;
        }
        
        .hidden {
            display: none !important;
        }
        
        .control-buttons {
            margin-top: 15px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏷️ AI Tag Generator</h1>
            <p>Generate smart tags and keywords for your products using AI</p>
        </div>
        
        <div class="content">
            <!-- Step 1: Upload CSV -->
            <div class="step" id="step1">
                <div class="step-title">
                    <span class="step-number">1</span>
                    Upload CSV File
                </div>
                <input type="file" id="csvFile" accept=".csv">
                <button class="btn btn-primary" onclick="uploadFile()">Upload</button>
                <div class="status" id="uploadStatus"></div>
            </div>
            
            <!-- Step 2: Configure -->
            <div class="step hidden" id="step2">
                <div class="step-title">
                    <span class="step-number">2</span>
                    Configure Processing
                </div>
                
                <div style="margin-bottom: 20px;">
                    <label style="font-weight: 600; display: block; margin-bottom: 10px;">OpenAI API Key:</label>
                    <input type="password" id="apiKey" placeholder="sk-...">
                </div>
                
                <div style="margin-bottom: 20px;">
                    <label style="font-weight: 600; display: block; margin-bottom: 10px;">Select Columns to Use:</label>
                    <div class="column-list" id="columnList"></div>
                </div>
                
                <div style="margin-bottom: 20px;">
                    <label style="font-weight: 600; display: block; margin-bottom: 10px;">Custom Prompt (Optional):</label>
                    <textarea id="customPrompt" placeholder="e.g., Generate SEO-friendly keywords and tags for this product, focusing on customer benefits..."></textarea>
                </div>
                
                <button class="btn btn-primary" onclick="startProcessing()">Start Processing</button>
            </div>
            
            <!-- Step 3: Processing -->
            <div class="step hidden" id="step3">
                <div class="step-title">
                    <span class="step-number">3</span>
                    Processing
                </div>
                
                <div class="progress-container" style="display: block;">
                    <div class="progress-bar">
                        <div class="progress-fill" id="progressFill" style="width: 0%">0%</div>
                    </div>
                    <div style="margin-top: 10px; text-align: center; color: #666;" id="progressText">
                        Processing 0 of 0 rows...
                    </div>
                </div>
                
                <div class="control-buttons">
                    <button class="btn btn-secondary" id="pauseBtn" onclick="pauseProcessing()">⏸ Pause</button>
                    <button class="btn btn-success hidden" id="resumeBtn" onclick="resumeProcessing()">▶ Resume</button>
                    <button class="btn btn-primary" onclick="downloadResults()">📥 Download Results</button>
                </div>
                
                <div class="status info" style="display: block; margin-top: 20px;">
                    <strong>💡 Tip:</strong> You can download the results at any time to save your progress!
                </div>
                
                <div class="status" id="processingStatus"></div>
            </div>
        </div>
    </div>
    
    <script>
        let sessionId = null;
        let columns = [];
        let totalRows = 0;
        let processedRows = 0;
        let isPaused = false;
        let isProcessing = false;
        
        function showStatus(elementId, message, type) {
            const el = document.getElementById(elementId);
            el.textContent = message;
            el.className = `status ${type}`;
            el.style.display = 'block';
        }
        
        async function uploadFile() {
            const fileInput = document.getElementById('csvFile');
            const file = fileInput.files[0];
            
            if (!file) {
                showStatus('uploadStatus', 'Please select a file', 'error');
                return;
            }
            
            const formData = new FormData();
            formData.append('file', file);
            
            try {
                showStatus('uploadStatus', 'Uploading...', 'info');
                
                const response = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                if (response.ok) {
                    sessionId = data.session_id;
                    columns = data.columns;
                    totalRows = data.row_count;
                    
                    showStatus('uploadStatus', `File uploaded successfully! Found ${totalRows} rows and ${columns.length} columns.`, 'success');
                    
                    // Populate column list
                    const columnList = document.getElementById('columnList');
                    columnList.innerHTML = columns.map(col => `
                        <div class="column-item">
                            <input type="checkbox" id="col_${col}" value="${col}">
                            <label for="col_${col}">${col}</label>
                        </div>
                    `).join('');
                    
                    // Show step 2
                    document.getElementById('step2').classList.remove('hidden');
                } else {
                    showStatus('uploadStatus', data.error || 'Upload failed', 'error');
                }
            } catch (error) {
                showStatus('uploadStatus', 'Error: ' + error.message, 'error');
            }
        }
        
        async function startProcessing() {
            const apiKey = document.getElementById('apiKey').value.trim();
            const customPrompt = document.getElementById('customPrompt').value.trim();
            
            if (!apiKey) {
                alert('Please enter your OpenAI API key');
                return;
            }
            
            const selectedColumns = [];
            columns.forEach(col => {
                const checkbox = document.getElementById(`col_${col}`);
                if (checkbox && checkbox.checked) {
                    selectedColumns.push(col);
                }
            });
            
            if (selectedColumns.length === 0) {
                alert('Please select at least one column');
                return;
            }
            
            // Show step 3
            document.getElementById('step3').classList.remove('hidden');
            isProcessing = true;
            processedRows = 0;
            
            // Process rows
            await processRows(apiKey, selectedColumns, customPrompt);
        }
        
        async function processRows(apiKey, selectedColumns, customPrompt) {
            while (processedRows < totalRows && isProcessing && !isPaused) {
                try {
                    const response = await fetch('/process', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json'
                        },
                        body: JSON.stringify({
                            session_id: sessionId,
                            selected_columns: selectedColumns,
                            custom_prompt: customPrompt,
                            api_key: apiKey,
                            start_index: processedRows
                        })
                    });
                    
                    const data = await response.json();
                    
                    if (data.success) {
                        processedRows = data.processed;
                        updateProgress();
                        
                        if (processedRows >= totalRows) {
                            showStatus('processingStatus', '✅ Processing completed!', 'success');
                            isProcessing = false;
                            document.getElementById('pauseBtn').disabled = true;
                            break;
                        }
                    } else if (data.error) {
                        showStatus('processingStatus', 'Error: ' + data.error, 'error');
                        isProcessing = false;
                        break;
                    }
                } catch (error) {
                    showStatus('processingStatus', 'Error: ' + error.message, 'error');
                    isProcessing = false;
                    break;
                }
            }
        }
        
        function updateProgress() {
            const percentage = (processedRows / totalRows * 100).toFixed(1);
            document.getElementById('progressFill').style.width = percentage + '%';
            document.getElementById('progressFill').textContent = percentage + '%';
            document.getElementById('progressText').textContent = `Processing ${processedRows} of ${totalRows} rows...`;
        }
        
        async function pauseProcessing() {
            isPaused = true;
            document.getElementById('pauseBtn').classList.add('hidden');
            document.getElementById('resumeBtn').classList.remove('hidden');
            
            await fetch('/pause', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ session_id: sessionId })
            });
            
            showStatus('processingStatus', '⏸ Processing paused', 'info');
        }
        
        async function resumeProcessing() {
            isPaused = false;
            document.getElementById('pauseBtn').classList.remove('hidden');
            document.getElementById('resumeBtn').classList.add('hidden');
            
            await fetch('/resume', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ session_id: sessionId })
            });
            
            showStatus('processingStatus', '▶ Processing resumed', 'info');
            
            const apiKey = document.getElementById('apiKey').value.trim();
            const customPrompt = document.getElementById('customPrompt').value.trim();
            const selectedColumns = [];
            columns.forEach(col => {
                const checkbox = document.getElementById(`col_${col}`);
                if (checkbox && checkbox.checked) {
                    selectedColumns.push(col);
                }
            });
            
            await processRows(apiKey, selectedColumns, customPrompt);
        }
        
        function downloadResults() {
            window.location.href = `/download/${sessionId}`;
        }
    </script>
</body>
</html>'''
    
    with open('templates/index.html', 'w', encoding='utf-8', newline='') as f:
        f.write(html_content)
    try:
        import sys
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass
    
    print("\n" + "="*60)
    print("🚀 AI Tag Generator Server Starting...")
    print("="*60)
    print("\n📝 Instructions:")
    print("1. Open your browser and go to: http://localhost:5000")
    print("2. Upload your CSV file")
    print("3. Enter your OpenAI API key")
    print("4. Select columns to use for tag generation")
    print("5. Optionally add a custom prompt")
    print("6. Click 'Start Processing'")
    print("\n💡 Features:")
    print("✓ Real-time processing without page reload")
    print("✓ Pause/Resume functionality")
    print("✓ Download results anytime (even during processing)")
    print("✓ Beautiful, modern interface")
    print("\n" + "="*60 + "\n")
    
    app.run(debug=True, port=5000)