document.addEventListener('DOMContentLoaded', function() {
    // Single image prediction
    const uploadForm = document.getElementById('uploadForm');
    const fileInput = document.getElementById('fileInput');
    const resultContainer = document.getElementById('resultContainer');
    const errorContainer = document.getElementById('errorContainer');
    const errorText = document.getElementById('errorText');
    const resultImage = document.getElementById('resultImage');
    const predictionText = document.getElementById('predictionText');
    const confidenceText = document.getElementById('confidenceText');
    const topPredictions = document.getElementById('topPredictions');
    
    // Batch prediction elements
    const batchUploadForm = document.getElementById('batchUploadForm');
    const batchFileInput = document.getElementById('batchFileInput');
    const batchResultContainer = document.getElementById('batchResultContainer');
    const batchResults = document.getElementById('batchResults');
    
    // Single image prediction
    uploadForm.addEventListener('submit', function(e) {
        e.preventDefault();
        
        if (!fileInput.files.length) {
            showError('Please select an image file');
            return;
        }
        
        const formData = new FormData();
        formData.append('file', fileInput.files[0]);
        
        // Show loading state
        showLoading(uploadForm);
        
        fetch('/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => {
                    throw new Error(err.error || `Server error: ${response.status}`);
                });
            }
            return response.json();
        })
        .then(data => {
            if (data.success) {
                hideError();
                displayResult(data);
            } else {
                showError(data.error || 'Prediction failed');
            }
        })
        .catch(error => {
            console.error('Error:', error);
            showError(error.message || 'An error occurred during prediction');
        })
        .finally(() => {
            hideLoading(uploadForm);
        });
    });
    
    // Batch prediction
    batchUploadForm.addEventListener('submit', function(e) {
        e.preventDefault();
        
        if (!batchFileInput.files.length) {
            showError('Please select at least one image file');
            return;
        }
        
        const formData = new FormData();
        for (let i = 0; i < batchFileInput.files.length; i++) {
            formData.append('files', batchFileInput.files[i]);
        }
        
        // Show loading state
        showLoading(batchUploadForm);
        
        fetch('/batch_predict', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => {
                    throw new Error(err.error || `Server error: ${response.status}`);
                });
            }
            return response.json();
        })
        .then(data => {
            if (data.results) {
                hideError();
                displayBatchResults(data.results);
            } else {
                showError(data.error || 'Batch prediction failed');
            }
        })
        .catch(error => {
            console.error('Error:', error);
            showError(error.message || 'An error occurred during batch prediction');
        })
        .finally(() => {
            hideLoading(batchUploadForm);
        });
    });
    
    function showLoading(form) {
        const submitBtn = form.querySelector('button[type="submit"]');
        const originalText = submitBtn.textContent;
        submitBtn.disabled = true;
        submitBtn.dataset.originalText = originalText;
        submitBtn.innerHTML = '<span class="loading-spinner"></span> Processing...';
    }
    
    function hideLoading(form) {
        const submitBtn = form.querySelector('button[type="submit"]');
        submitBtn.disabled = false;
        submitBtn.textContent = submitBtn.dataset.originalText;
    }
    
    function displayResult(data) {
        resultImage.src = data.image_url;
        predictionText.textContent = `Prediction: ${data.prediction}`;
        confidenceText.textContent = `Confidence: ${data.confidence}`;
        
        // Display top predictions
        topPredictions.innerHTML = '<h6>Top Predictions:</h6>';
        data.top_predictions.forEach(pred => {
            const predElement = document.createElement('div');
            predElement.className = 'prediction-item';
            predElement.textContent = `${pred.class}: ${pred.confidence}`;
            topPredictions.appendChild(predElement);
        });
        
        resultContainer.style.display = 'block';
        
        // Scroll to results
        resultContainer.scrollIntoView({ behavior: 'smooth' });
    }
    
    function displayBatchResults(results) {
        batchResults.innerHTML = '';
        
        results.forEach(result => {
            if (result.success) {
                const resultElement = document.createElement('div');
                resultElement.className = 'batch-result card mb-3';
                resultElement.innerHTML = `
                    <div class="card-body">
                        <div class="row">
                            <div class="col-md-3">
                                <img src="${result.image_url}" class="img-fluid rounded" alt="${result.filename}">
                            </div>
                            <div class="col-md-9">
                                <h5>${result.filename}</h5>
                                <p class="mb-1"><strong>Prediction:</strong> ${result.prediction}</p>
                                <p class="mb-0"><strong>Confidence:</strong> ${result.confidence}</p>
                            </div>
                        </div>
                    </div>
                `;
                batchResults.appendChild(resultElement);
            } else {
                const errorElement = document.createElement('div');
                errorElement.className = 'batch-result alert alert-warning';
                errorElement.textContent = `${result.filename}: ${result.error}`;
                batchResults.appendChild(errorElement);
            }
        });
        
        batchResultContainer.style.display = 'block';
        
        // Scroll to results
        batchResultContainer.scrollIntoView({ behavior: 'smooth' });
    }
    
    function showError(message) {
        errorText.textContent = message;
        errorContainer.style.display = 'block';
        resultContainer.style.display = 'none';
        batchResultContainer.style.display = 'none';
    }
    
    function hideError() {
        errorContainer.style.display = 'none';
    }
    
    // Clear file inputs when page loads
    fileInput.value = '';
    batchFileInput.value = '';
});