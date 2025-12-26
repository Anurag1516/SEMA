# SEMA
Ai Assisted Behavioural Malware Classifier

Overview
SeMA is a dynamic malware behavior classification system designed to overcome the limitations of traditional signature-based detection. As modern malware increasingly uses obfuscation, polymorphism, and behavior-mimicking techniques, static analysis often fails.  
SeMA analyzes Windows API call sequences gathered from sandboxed execution environments to classify malware into families such as Trojan, Backdoor, Dropper, Worm, Virus, Spyware, and Adware. The system introduces a semantic-aware approach, combining lightweight binary screening with a deep behavioral classifier to ensure accurate, explainable, and confidence-aware threat detection.  
🚀 Key Features
Multi-Tier Detection Architecture: Combines a lightweight binary screener with a deep semantic behavioral classifier.  
Semantic API Abstraction: Maps raw API calls to high-level behavioral intents (e.g., Memory Manipulation, Injection) to reduce noise and improve generalization.  
Open-Set Confidence Handling: Unlike traditional classifiers that force a decision, SeMA flags low-confidence samples as "Unknown/Novel Malware," reducing false attribution.  
Explainable AI (XAI): Includes a gradient-based explainability layer that links decisions to specific API calls, providing analysts with interpretable insights.  
Dual-Input Learning: Utilizes both raw API identifiers and semantic behavioral categories for robust feature extraction.  
🏗️ System Architecture
The detection pipeline consists of four main stages, designed to balance speed, accuracy, and interpretability.  
1. Tier-1 Binary Screening
Goal: Filter benign vs. malicious traces.
Mechanism: A lightweight machine learning classifier acts as a gatekeeper, ensuring only suspicious samples proceed to deep analysis.  
2. Tier-2 Semantic Behavior Classifier
Goal: Fine-grained family classification.
Mechanism: A Deep Learning model processes full-length API sequences (up to 1000 calls) using a dual-input architecture:
Channel 1: Raw API call identifiers.
Channel 2: Semantic behavioral categories derived from API grouping.  
3. Confidence-Based Decision Engine
High Confidence: Accepts the prediction.
Low Confidence (< 40%): Labels the sample as UNKNOWN/NOVEL, preventing forced misclassification of new threats.  
4. Explainability Layer
Generates saliency maps for confident predictions, highlighting the top contributing API names and behavioral intents for the security analyst.

🧠 Methodology & Models
The system employs a hybrid Deep Learning architecture tailored for sequential data.


Local Patterning Conv1D (128 filters) Efficiently captures localized sequences of system calls representing specific sub-actions.

Temporal Context Bidirectional LSTM Analyzes execution sequences in both forward and backward directions to understand full context.

API Categorization Semantic Mapping Reduces vocabulary complexity and handles "API aliasing" (different APIs doing the same thing).

Classification Softmax (Multi-class) Outputs probability distribution across malware families.

Explainability Gradient-Saliency
