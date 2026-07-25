/* Smart Lender Dashboard Logic */

document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const form = document.getElementById('loan-evaluation-form');
    const resultsPanel = document.getElementById('results-panel');
    
    // Panel States
    const stateIdle = document.getElementById('state-idle');
    const stateLoading = document.getElementById('state-loading');
    const stateResults = document.getElementById('state-results');
    
    // Result Fields
    const decisionBanner = document.getElementById('decision-banner');
    const decisionIcon = document.getElementById('decision-icon');
    const resultTitle = document.getElementById('result-title');
    const resultConfidence = document.getElementById('result-confidence');
    const confidenceBar = document.getElementById('confidence-bar');
    const resultRiskLevel = document.getElementById('result-risk-level');
    
    // Diagnostic Fields
    const diagIncome = document.getElementById('diag-income');
    const diagLoan = document.getElementById('diag-loan');
    const diagLti = document.getElementById('diag-lti');
    const diagCredit = document.getElementById('diag-credit');
    const explanationBox = document.getElementById('explanation-box');

    // Scenario Pre-fill Profile Targets
    const scenarioLowRisk = {
        Gender: 'Male',
        Married: 'Yes',
        Dependents: '0',
        Education: 'Graduate',
        Self_Employed: 'No',
        ApplicantIncome: '8500',
        CoapplicantIncome: '2500',
        LoanAmount: '180',
        Loan_Amount_Term: '360',
        Credit_History: '1.0',
        Property_Area: 'Semiurban'
    };

    const scenarioHighRisk = {
        Gender: 'Female',
        Married: 'No',
        Dependents: '3+',
        Education: 'Not Graduate',
        Self_Employed: 'Yes',
        ApplicantIncome: '2800',
        CoapplicantIncome: '0',
        LoanAmount: '290',
        Loan_Amount_Term: '360',
        Credit_History: '0.0',
        Property_Area: 'Rural'
    };

    // Scenario Buttons Event Handlers
    document.getElementById('btn-scenario-low').addEventListener('click', () => {
        fillForm(scenarioLowRisk);
        flashFormHighlight('green-glow');
    });

    document.getElementById('btn-scenario-high').addEventListener('click', () => {
        fillForm(scenarioHighRisk);
        flashFormHighlight('red-glow');
    });

    // Populate helper
    function fillForm(profile) {
        Object.keys(profile).forEach(key => {
            const element = document.getElementsByName(key)[0];
            if (element) {
                element.value = profile[key];
            }
        });
    }

    // Interactive Visual Glow helper
    function flashFormHighlight(className) {
        const formCard = document.querySelector('.form-card');
        formCard.classList.remove('green-glow', 'red-glow');
        
        // Force reflow
        void formCard.offsetWidth;
        
        formCard.classList.add(className);
        setTimeout(() => {
            formCard.classList.remove(className);
        }, 1500);
    }

    // Submit handler
    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        // Basic client validation check
        if (!form.checkValidity()) {
            form.reportValidity();
            return;
        }

        // Gather data
        const formData = new FormData(form);
        const data = {};
        formData.forEach((value, key) => {
            data[key] = value;
        });

        // Toggle to Loading State
        showState(stateLoading);

        // Add small artificial delay (e.g. 700ms) for high-end computation feel
        setTimeout(async () => {
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(data)
                });

                if (!response.ok) {
                    throw new Error('API server returned error status.');
                }

                const result = await response.json();
                
                if (result.status === 'success') {
                    renderPredictionResults(result, data);
                } else {
                    renderErrorState(result.message || 'An unexpected analysis fault occurred.');
                }
            } catch (error) {
                renderErrorState('Failed to connect to the predictive backend server. Please verify app.py is online.');
                console.error(error);
            }
        }, 750);
    });

    function showState(activeState) {
        [stateIdle, stateLoading, stateResults].forEach(state => {
            if (state) state.classList.add('hidden');
        });
        if (activeState) activeState.classList.remove('hidden');
    }

    function renderPredictionResults(res, originalInputs) {
        const isApproved = res.prediction === 'Approved';
        
        // 1. Reset Classes & Set Banner Decision Style
        decisionBanner.className = 'result-decision-header';
        decisionBanner.classList.add(isApproved ? 'approved-status' : 'rejected-status');
        
        // Update Decision Banner Labels
        resultTitle.textContent = isApproved ? 'Application Approved' : 'Application Rejected';
        decisionIcon.innerHTML = isApproved 
            ? '<i class="fa-solid fa-circle-check"></i>' 
            : '<i class="fa-solid fa-circle-xmark"></i>';
        
        // 2. Animate and Update Confidence meter
        resultConfidence.textContent = `${res.confidence_score}%`;
        confidenceBar.style.width = '0%';
        // Animate progression width bar
        setTimeout(() => {
            confidenceBar.style.width = `${res.confidence_score}%`;
        }, 100);
        
        // 3. Set Risk level badges classes
        resultRiskLevel.textContent = res.risk_level;
        resultRiskLevel.className = 'risk-badge'; // reset
        if (res.risk_level === 'Low Risk') {
            resultRiskLevel.classList.add('low-risk');
        } else if (res.risk_level === 'Medium Risk') {
            resultRiskLevel.classList.add('medium-risk');
        } else {
            resultRiskLevel.classList.add('high-risk');
        }

        // 4. Update Analytical details values
        diagIncome.textContent = res.details.monthly_household_income;
        diagLoan.textContent = res.details.loan_amount_requested;
        diagLti.textContent = res.details.loan_to_annual_income_ratio;
        diagCredit.textContent = res.details.has_credit_history;
        
        // Clear text colors overrides
        diagLti.className = 'diag-val';
        diagCredit.className = 'diag-val';
        
        // Add color warnings to diagnostics rows if flag alerts are active
        if (res.details.lti_warning) {
            diagLti.classList.add('diag-warn');
        }
        if (res.details.credit_warning) {
            diagCredit.classList.add('diag-danger');
        }

        // 5. Inject Explainability summaries
        explanationBox.className = 'explanation-box'; // reset
        explanationBox.classList.add(isApproved ? 'success-theme' : 'error-theme');
        
        let explanationTitle = '';
        let explanationText = '';
        
        if (isApproved) {
            explanationTitle = '<span class="explanation-title"><i class="fa-solid fa-circle-check"></i> Underwriting Factors Favorable</span>';
            if (res.risk_level === 'Low Risk') {
                explanationText = 'Applicant displays robust household income alignment and stellar credit history records. Approval is classified as low hazard and is fast-tracked for underwriting.';
            } else {
                explanationText = 'Application approved, but with noted mid-level exposure. The debt leverage ratio is elevated, or details indicate slight income boundaries. Closer monitoring advised.';
            }
        } else {
            explanationTitle = '<span class="explanation-title"><i class="fa-solid fa-triangle-exclamation"></i> Critical Risks Identified</span>';
            if (res.details.credit_warning) {
                explanationText = 'REJECTION FACTOR: Bureau records indicate absence of or highly negative history scores. This is the primary negative credit index.';
            } else if (res.details.lti_warning) {
                explanationText = 'REJECTION FACTOR: Requested loan scale significantly outstrips annual income benchmarks (exceeds DTI limits). High risk of insolvency.';
            } else {
                explanationText = 'REJECTION FACTOR: Multivariable risk alignment indicates general financial distress (combination of low income, dependents count, and regional area profile).';
            }
        }
        
        explanationBox.innerHTML = explanationTitle + '<p style="margin-top: 8px;">' + explanationText + '</p>';

        // Render Panel State to display result UI
        showState(stateResults);
    }

    function renderErrorState(errorMessage) {
        showState(stateResults);
        
        decisionBanner.className = 'result-decision-header rejected-status';
        resultTitle.textContent = 'Evaluation Error';
        decisionIcon.innerHTML = '<i class="fa-solid fa-circle-exclamation"></i>';
        
        resultConfidence.textContent = 'N/A';
        confidenceBar.style.width = '0%';
        
        resultRiskLevel.textContent = 'Error';
        resultRiskLevel.className = 'risk-badge high-risk';
        
        diagIncome.textContent = 'N/A';
        diagLoan.textContent = 'N/A';
        diagLti.textContent = 'N/A';
        diagCredit.textContent = 'N/A';
        
        explanationBox.className = 'explanation-box error-theme';
        explanationBox.innerHTML = '<span class="explanation-title"><i class="fa-solid fa-circle-xmark"></i> Server Fault</span><p style="margin-top: 8px;">' + errorMessage + '</p>';
    }
});
