
```mermaid
graph TD
    subgraph "Doctor's Local Machine"
        U[User (Doctor)] -->|1. Upload X-Ray Image| UI[Streamlit Dashboard (Frontend)]
        
        UI -->|2. Send Image| P[Image Preprocessing]
        
        P -->|Resize to 224x224 & Normalize| FE[Feature Extractor]
        
        subgraph "Backend Logic (Python/TensorFlow)"
            FE[EfficientNetB0 (Frozen)]
            FE -->|"Extract Feature Vector (1280)"| CL[Classifier]
            
            CL[Linear SVM Model] -->|"Prediction (Normal/Pneumonia)"| UI
            CL -->|"Confidence Score"| UI
            
            FE -->|"Spatial Features (7x7x1280)"| GC[Explainability Module]
            CL -->|Weights| GC
            
            GC[Grad-CAM Generator] -->|"Heatmap Overlay"| UI
        end
        
        UI -->|3. Request Report| RG[PDF Report Generator]
        RG -->|Generate PDF| D[Medical Report.pdf]
        D -->|Download| U
    end
    
    style UI fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    style FE fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style CL fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px
    style GC fill:#fce4ec,stroke:#880e4f,stroke-width:2px
```
