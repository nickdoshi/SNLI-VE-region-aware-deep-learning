## Fine-Tuned Baseline Model Observations

### Performance Metrics

- Validation Weighted-F1 improved from 0.64 --> 0.78, showing substantial gain in multimodal understanding
- Both classes now balanced:
  - Entailment recall increased (0.80) — model better captures visual-textual alignment
  - Contradiction recall decreased slightly (0.74) — acceptable trade-off given stronger entailment grounding
- Misclassified samples dropped from 2,179 --> 1,329 
- Generalisation Gap: 0.8179 - 0.7764 = 0.0415
    - Low/Moderate gap shows signs that the model is learning rather than just memorising train set

### Learning Behaviour

- Loss curves show smooth, continuous convergence with no early plateau or divergence
- Loss and Weighted F1 show signs that the curves are about to diverge --> model is fitting just right
- Fine-tuning unlocked encoder adaptability
- Weighted-F1 trajectory is stable and consistently high, showing the model escaped previous local minima

### Calibration and Confidence

- Calibration curve is much closer to the diagonal, still slightly overconfident for lower probabilities and underconfident for larger probabilities
- Probability density is now normally distributed, unlike previous clustering around 0.4–0.6 — the model is more decisive

### Qualitative Errors

- Residual errors are attribute-level (e.g., “black dog with blue collar” misread as red)
- Model captures global scene context, but still struggles with fine-grained reasoning
    - EDA revealed majority of the images are not requiring fine-grained details
    - So our model did not learn these features
- Some mislabels in dataset contribute to observed “errors” (e.g. "the men are on the sidewalk" when the image is 3 men on the sidewalk)


### Conclusion

Fine-tuning yielded a systematic, interpretable improvement over the hypertuned baseline across metrics and behaviour
- Stronger cross-modal grounding
- Better calibration and confidence separation
- More semantically coherent error patterns



# Region Aware Model

From the Baseline Model's architecture:
- Simple concatenation fusion failed to model fine-grained correspondences between visual regions and textual phrases
- Model often produced overconfident predictions, focusing on global similarity rather than local fine-grained detail alignment (e.g., color, object interaction)


To address these issues, I use Region-Aware architecture introduces cross-modal attention.

**Visual Encoder**
- EfficientNet-B2 pretrained on ImageNet, same as baseline to ensure comparability
- Outputs region-level feature maps (H × W × C) rather than pooled global embeddings
- Feature maps are reshaped into region tokens (B × HW × C) and projected into a shared 512-dimensional embedding space
- Trainable parameter control: only unfreezed during fine-tuning, to preserve learned low-level priors while enabling regional adaptation

    - Global pooling discarded spatial structure, limiting the model’s ability to attend to local details
    - Keeping region tokens allows text–vision alignment at the sub-object level

**Text Encoder**
- BERT Base (uncased) backbone from Keras Hub, same as baseline
- Produces contextual sequence embeddings for each token, alongside a pooled [CLS] representation
- Token-level embeddings are projected into the same 512-D shared space as visual regions

    - Instead of only using the [CLS] vector, the model retains per-token embeddings so that individual words (e.g., “dog,” “blue,” “collar”) can align with visual regions during attention
    

**Fusion Method**
- A Multi-Head Attention layer (4 heads, key_dim=64) enables each text token to attend to the most relevant visual region
    - Balance complexity with multi-modal alignment
    - Will tune between 2-8 heads and 32-128 key_dim
- Output is globally pooled and fused with the [CLS] embedding to preserve both global and local context
    - Addresses the baseline’s inability to distinguish visually similar but semantically different images
- Concatenate pooled text and region-attended representations

**Classification Head**
- Dense(512, ReLU)
- Dropout(0.3)
- Dense(128, ReLU)
- Dropout(0.2)
- Dense(1, Sigmoid)

Optimizer
- AdamW (5e-5 LR, 1e-5 decay)
    - Slightly lower for more smooth convergance
    - L2 Regularisation to prevent overfitting and unstable parameters

Issues
- Higher computational and memory cost due to region-level attention and additional parameters
- Constrained by dataset size — may not reach full potential without larger-scale multimodal training
- Attention may sometimes diffuse across the entire image for ambiguous text queries

# Observations

- Weighted-F1: 0.76, slightly below the fine-tuned baseline (0.78) but more balanced across classes
    - F1 Contradiction=0.760
    - F1 Entailment=0.754
- Generalisation Gap (F1): 0.8066-0.7578 = 0.0488 (moderate)
- Validation F1 stabilises at a high level, with smoother convergence than pre fine-tuned models
- Confusion matrix shows symmetrical class performance
    - Equilibrium in entailment and contradiction reasoning
- Calibration curve show higher densities fall within the ambiguous range (0.4-0.6) compared to the fine-tuned baseline
    - Model is less decisive about more images --> model remains cautious on ambiguous pairs, there are more ambiguous pairs
- Calibration curve resembles a sharper sigmoid function at both ends than the Fine-tuned Baseline
    - Ambiguity is strategic, the samples that are not within the ambiguous range are correct a higher percentage of the time (driving the true probability closer to 0 or 1 on either end of the predicted range)

Qualitative Errors
- “The hat is green” -> misled by background color dominance.
- “Dogs are begging for food” -> confused by no food in the image, lacks implied knowledge
- “Men chase a bull on horseback” -> worrying mistake, very obvious entailment


Conclusion
- Aware of ambiguous visual-text pairings
- Highly accurate when confident

# Hyperparameter Tuning Strategy

- two-phase Optuna tuning process was used
- Wide hyperparameter search space followed by targeted search

Phase 1: 
- Subset Training for efficiency
    - 300/856 batches for train
    - 75/183 batches for validation
    - 8 epochs, shorter runs to estimate directional performance
- Wide search space to explore diverse configurations of attention size, projection depth, and regularisation

| Parameter              | Range                          | Purpose                                                         |
| ---------------------- | ------------------------------ | --------------------------------------------------------------- |
| `proj_dim`             | [128, 256, 384, 512, 640, 768] | Shared multimodal embedding size (affects capacity and alignment) |
| `num_heads`            | [2–8]                          | Multi-head attention complexity (spatial reasoning granularity) |
| `key_dim`              | [32–128]                       | Feature subspace per attention head                             |
| `dropout1`, `dropout2` | [0.2–0.5], [0.1–0.4]           | Regularisation of fusion head                                   |
| `gamma`, `alpha`       | [2.0–5.0], alpha=1.0         | Focal loss parameters (class imbalance control)                 |
| `weight_decay`         | 1e-6–1e-4 (log scale)          | L2 regularisation via AdamW                                     |
- Wish to not find the perfect configuration but which hyperparameters matter vs have diminishing returns

Observations: 
- proj_dim=512 consistently yielded high representational stability — fixed in Phase 2
- Large head counts (>6) produced diminishing returns relative to cost
- Dropout 1 around 0.3 balanced generalisation and overfitting
- Small weight decay (1e-6) with Large Dropout (0.3 and 0.4) performed better

Phase 2:
- Narrow tuning to the most impactful hyperparameters identified in Phase 1

- Refined Search Space
    - num_head: 2-6
    - key_dim: 32-128
    - dropout2: 0.2-0.4
    - weight_decay: 1e-6–1e-5 (log scale)
    - Fixed: proj_dim=512, dropout1=0.3, alpha=1.0, gamma=3.0
    
- Training Setup
    - Full train/val sets
    - 25 epochs
    - Callbacks, validation weighted F1 primary objective
    
