# DAME Workflow: Dominance-Aware Multiple-choice Evaluation

## Overview

This workflow evaluates SAE (Sparse Autoencoder) feature interpretability using a **dominance-aware approach** with a **3-way ranking task**. Features are ranked by mean dominance (average contribution percentage across all input tokens), not firing frequency. The evaluation uses a 3-bin strategy and asks the LLM to rank 3 examples by activation strength.

## High-Level Pipeline

```
1. Pass 0 (Fast Dominance Counting) → 2. Filter (≥80) & Quantile Sampling (by dominance)
→ 3. Collection & 3-Bin Strategy → 4. Explanation Generation (top 20, max 15 words)
→ 5. 3-Way Ranking Evaluation (4 metrics) → 6. Results & Visualization
```

---

## Step-by-Step Workflow

### Step 0: Initialization

**What happens:**
- Load model (e.g., Gemma-2-2B, Pythia-160m)
- Load SAE (from SAE Bench format)
- Setup activation store (for batching and tokenization)
- Detect SAE architecture (signed vs unsigned activations)

**Output:**
- Model, SAE, and activation store ready
- Device configured (CPU/GPU)

---

### Step 1: Pass 0 - Feature Discovery (Fast Dominance Counting)

**Purpose:** Compute mean dominance for each feature (not firing frequency)

**What happens:**
1. Scan N batches (typically 50 for discovery)
2. For each batch:
   - Get tokens: `batch_tokens = store.get_batch_tokens()` → `[batch_size=32, seq_len=16]`
   - Get model activations: `model_acts = store.get_activations(batch_tokens)` → `[batch, seq, d_in]`
   - Encode through SAE: `sae_acts = sae.encode(model_acts_flat)` → `[batch*seq, d_sae]`
   - For each token position and each feature:
     - Compute dominance: `|f_i(φ(x))| / Σ_j |f_j(φ(x))|`
     - Sum dominance across all token positions
3. After all batches:
   - Compute mean dominance: `mean_dominance[i] = dominance_sum[i] / total_token_positions`
   - Count firing sequences (for filtering): `firing_count[i] = count of sequences where max_activation > 0`

**Memory:** O(n_features) - only stores dominance sums and counts, not activations

**Output:**
- `mean_dominance`: Array of mean dominance per feature
- `sequence_firing_counts`: Array of sequence firing counts per feature
- `total_sequences`: Total sequences processed

**Time:** ~2-3 minutes (fast - only counting)

**Example:**
```
Total features: 4096
Active features: 3194 (78.0%)
Total sequences processed: 1,600
Dominance range: 0.000000 - 0.040093
Mean dominance: 0.000308
```

---

### Step 2: Feature Filtering & Quantile Sampling (by Dominance)

**Purpose:** Select features from different dominance quantiles for fair evaluation

**What happens:**
1. **Filter**: Keep only features with ≥80 sequence firings
   - `filtered_features = [f for f in active_features if sequence_firing_counts[f] >= 80]`
   - **Why 80?** Ensures enough data for 3-bin strategy: 20 for explanation + 40 for evaluation (20 in bin_A, 20 in bin_B) + 20 for bin_C = 80 total
2. **Sort**: Sort filtered features by **mean dominance** (descending) - **NOT firing frequency**
3. **Split into 4 quantiles:**
   - Q1 (0-25%): Highest dominance (most influential)
   - Q2 (25-50%): High dominance
   - Q3 (50-75%): Medium dominance
   - Q4 (75-100%): Lowest dominance (least influential)
4. **Sample**: Take 20 features from each quantile = 80 total features

**Why dominance-based ranking?**
- Dominance captures each feature's average contribution percentage
- More theoretically sound than firing frequency
- Ensures fair evaluation across the dominance spectrum

**Output:**
- `final_sampled_features`: List of 80 feature indices (20 per quantile)

**Time:** <1 second

**Example:**
```
Total features with ≥80 firings: 798
Dominance-based quantile sampling: 80 features
  - Q1 (highest dominance): 20 features, dominance range: 0.000299 - 0.040093 (mean: 0.000836)
  - Q2: 20 features, dominance range: 0.000180 - 0.000299 (mean: 0.000232)
  - Q3: 20 features, dominance range: 0.000093 - 0.000180 (mean: 0.000136)
  - Q4 (lowest dominance): 20 features, dominance range: 0.000000 - 0.000093 (mean: 0.000048)
```

---

### Step 3: Collection & 3-Bin Strategy

**Purpose:** Collect all sequences for sampled features and bin them into 3 activation levels

**What happens:**
1. Scan same batches as Pass 0
2. For each batch and each sampled feature:
   - Get all sequences where feature activated
   - Compute `max_activation` (for token-based) and `sum_activation` (for sentence-based)
   - Store all sequences (not just top N)
3. After all batches, for each feature:
   - **Sort all sequences by activation magnitude** (descending)
   - **Split at 50% mark** → HIGH half (top 50%) and LOW half (bottom 50%)
   - **Remove non-firing from HIGH half**
   - **Split remaining HIGH in the middle** → 2 sub-bins

**3-Bin Result:**
- **Top 20 sequences** → Reserved for explanation (excluded from questions)
- **BIN A (HIGH-high)**: Next 20 sequences with highest activations (sorted descending, top half of evaluation sequences)
- **BIN B (HIGH-low)**: Next 20 sequences with lower activations (sorted descending, bottom half of evaluation sequences)
- **BIN C (LOW)**: Bottom 20 sequences (lowest activations, may include non-firing)
- **Important**: bin_A has HIGHER activations than bin_B (ensured by sorting before splitting)

**Memory:** O(80 × sequences_per_feature) - stores all sequences for selected features

**Output:**
- `bin_A_sequences[feat_idx]`: HIGH-high sequences (token-based)
- `bin_B_sequences[feat_idx]`: HIGH-low sequences (token-based)
- `bin_C_sequences[feat_idx]`: LOW sequences (token-based)
- `bin_A_sum_sequences[feat_idx]`: HIGH-high sequences (sentence-based, sorted by sum)
- `bin_B_sum_sequences[feat_idx]`: HIGH-low sequences (sentence-based)
- `bin_C_sum_sequences[feat_idx]`: LOW sequences (sentence-based)
- `high_explanation_sequences[feat_idx]`: Top 20 sequences (for explanation)

**Time:** ~30-40 minutes (depends on number of sequences)

**Example:**
```
Feature 1247:
  Total sequences: 1600
  Firing sequences: 1545
  Top 20 sequences: Reserved for explanation (excluded from questions)
  BIN A (HIGH-high): 20 sequences (highest activations from evaluation set)
  BIN B (HIGH-low): 20 sequences (lower activations from evaluation set)
  BIN C (LOW): 20 sequences (lowest activations, may include non-firing)
  Total for evaluation: 60 sequences (20 explanation + 40 evaluation + 20 low)
```

---

### Step 4: Explanation Generation

**Purpose:** Generate concise natural language explanations for each feature

**What happens:**
1. For each sampled feature:
   - Use `high_explanation_sequences[feat_idx]` (top 20 sequences)
   - Build prompt showing sequences with **raw activation values** (rounded to 2 decimals)
   - Each sequence shows all tokens with their activation values
   - Call LLM (Mistral 7B or OpenAI gpt-4.1-nano) to generate explanation
   - Track which sequences were used (to exclude from evaluation)

**Activation Values:**
- **Raw values**: Not normalized, not binned
- **Format**: Rounded to 2 decimals (e.g., `8.50`, `0.00`, `12.34`)
- **Shown**: All tokens in sequence with their activation values

**Constraints (V2):**
- ✅ **40 token limit**: `max_new_tokens=40`
- ✅ **15 word maximum**: System prompt explicitly states "Explain in ONE complete sentence, maximum 15 words."
- ✅ **No frequency mentions**: Cannot mention "often", "frequently", "rarely", etc.
- ✅ **Focus on content**: What lexical/syntactic/semantic patterns cause activation

**Output:**
- `explanations[feat_idx]`: Dict with explanation text, prompt, metadata
- `explanation_sequence_ids`: Set of sequence IDs used (to exclude from evaluation)

**Example:**
```
Feature 1234:
  Explanation: "Detects mentions of cats in descriptive contexts."
  Used 20 high sequences
  Length: 12 words (within 15 word limit)
```

---

### Step 5: Evaluation Stage - 3-Way Ranking Task

**Purpose:** Test if explanations can correctly rank examples by activation strength

#### 5a. Token-Based Evaluation

**What happens:**
1. For each feature:
   - Get sequences from 3 bins: `bin_A_sequences` (20 sequences), `bin_B_sequences` (20 sequences), `bin_C_sequences` (20 sequences)
   - **Exclude explanation sequences** from all bins (already excluded during binning)
   - For each question (up to `max_questions=20`, all 20 questions used):
     - Sample 1 sequence from BIN A (HIGH-high, 20 available)
     - Sample 1 sequence from BIN B (HIGH-low, 20 available)
     - Sample 1 sequence from BIN C (LOW, 20 available)
     - Pick highest-activating token from each sequence
     - Build ranking question:
       ```
       Given the explanation: [EXPLANATION]
       Rank these 3 examples by activation strength (1=highest, 2=middle, 3=lowest):
       Example A: [text with highlighted token]
       Example B: [text with highlighted token]
       Example C: [text with highlighted token]
       
       Output only: A=?, B=?, C=?
       ```
     - **Important**: Does NOT show activation values
     - Call LLM to rank
     - True ranking: A=1 (highest), B=2 (middle), C=3 (lowest)
     - **Note**: bin_A has higher activations than bin_B (ensured by sorting before splitting)

**Scoring (4 metrics per question):**
1. **Perfect ranking accuracy**: Did LLM get exact order correct? (A=1, B=2, C=3)
2. **Rank correlation**: Spearman/Kendall tau between predicted and true ranking
3. **Pairwise accuracy**: A vs B, B vs C, A vs C - fraction of pairwise comparisons correct
4. **Rank distance**: Average absolute difference in rank positions

**Output:**
- `token_results[feat_idx]`: Dict with 4 metrics (mean across questions), per-question details

#### 5b. Sentence-Based Evaluation

**What happens:**
1. Similar to token-based, but:
   - Use `bin_A_sum_sequences`, `bin_B_sum_sequences`, `bin_C_sum_sequences`
   - Compare entire sentences (not individual tokens)
   - Question: "Rank these 3 sentences by activation strength (1=highest, 2=middle, 3=lowest)"
   - Same 4 metrics computed

**Output:**
- `sentence_results[feat_idx]`: Dict with 4 metrics (mean across questions), per-question details

**Example:**
```
Feature 1234:
  Sequences: 20 explanation + 20 bin_A + 20 bin_B + 20 bin_C = 80 total
  Token-based (20 questions):
    Perfect ranking: 0.65 (13/20 questions correct)
    Rank correlation: 0.72
    Pairwise accuracy: 0.80
    Rank distance: 0.35
  Sentence-based (20 questions):
    Perfect ranking: 0.60 (12/20 questions correct)
    Rank correlation: 0.68
    Pairwise accuracy: 0.75
    Rank distance: 0.45
```

---

### Step 6: Results & Visualization

**What happens:**
1. **Aggregate results**:
   - Per-feature: 4 metrics (token and sentence)
   - Per-quantile: Average of each metric for Q1, Q2, Q3, Q4
   - Overall: Mean of each metric across all features
2. **Save results**:
   - `results.json`: Complete results with per-question details
   - Includes all explanations, questions, predictions, and metrics
3. **Create plots**:
   - `dame_perfect_ranking_plot.png`: Perfect ranking accuracy by quantile
   - `dame_correlation_plot.png`: Rank correlation by quantile
   - `dame_pairwise_plot.png`: Pairwise accuracy by quantile
   - `dame_rank_distance_plot.png`: Rank distance by quantile

**Output:**
```
/data/gavin/sae/benchmark/mono/dame/
├── {benchmark}/{width}/{sae_type}/{trainer}/
│   ├── results.json
│   ├── dame_perfect_ranking_plot.png
│   ├── dame_correlation_plot.png
│   ├── dame_pairwise_plot.png
│   └── dame_rank_distance_plot.png
```

---

## Key Design Decisions

### 1. Why Dominance-Based Ranking?

**Problem**: Firing frequency C_i doesn't capture feature influence
- Feature could fire frequently but with low activation
- Feature could fire rarely but dominate when it fires

**Solution**: Mean dominance ρ̄_i = E_x[|f_i(φ(x))| / Σ_j |f_j(φ(x))|]
- Captures average contribution percentage across all inputs
- More theoretically sound metric
- Includes positions where feature doesn't fire (contributes 0%)

### 2. Why 80 Firing Examples Minimum?

**Reason**: Need enough data for 3-bin strategy
- Top 20 for explanation (reserved, excluded from questions)
- Next 40 for evaluation: split into bin_A (20) and bin_B (20)
- Bottom 20 for bin_C (low contrast)
- Total: 20 + 40 + 20 = 80 sequences minimum

**Old threshold (40)**: Insufficient for 3-bin strategy with explanation exclusion

### 3. Why 3-Bin Strategy?

**Old Approach**: 2 bins (high/low, median split)
- Problem: Unclear separation, hard to form fair questions

**New Approach**: 3 bins (HIGH-high, HIGH-low, LOW)
- Clear hierarchy: A > B > C (bin_A has higher activations than bin_B, ensured by sorting)
- Each bin has 20 sequences (balanced for fair sampling)
- Enables ranking task (not just binary choice)
- Fair evaluation: LLM must distinguish between 3 levels
- 20 questions per feature (one from each bin)

### 4. Why 3-Way Ranking Task?

**Old Approach**: Binary multiple-choice ("Which has highest activation?")
- Problem: Too easy, doesn't test fine-grained understanding

**New Approach**: 3-way ranking ("Rank by activation: 1=highest, 2=middle, 3=lowest")
- More challenging: LLM must order all 3 correctly
- Richer evaluation: 4 metrics capture different aspects of ranking quality
- Better test: Requires understanding of relative activation strengths

### 5. Why 4 Metrics?

**Perfect ranking**: All-or-nothing - did LLM get exact order?
**Rank correlation**: Continuous measure - how well do rankings align?
**Pairwise accuracy**: Partial credit - how many pairwise comparisons correct?
**Rank distance**: Error magnitude - how far off was the ranking?

Each metric captures a different aspect of ranking quality.

### 6. Why 15 Word Limit for Explanations?

**Reason**: Encourage concise, focused explanations
- Forces LLM to identify core pattern
- Avoids verbose, ambiguous explanations
- Makes evaluation task clearer and more fair

**Implementation**: `max_new_tokens=40` with explicit prompt constraint

### 7. Why Exclude Explanation Sequences from Questions?

**Reason**: Prevent data leakage
- Explanations are generated from top 20 sequences
- Questions should test generalization, not memorization
- Ensures fair evaluation: LLM must use explanation, not sequence memory

---

## Memory Management

### During Collection:
- **Pass 0**: O(n_features) - only dominance sums and counts
- **Collection**: O(80 × sequences_per_feature) - stores all sequences for selected features
- **Binning**: In-place sorting and splitting

### After Each SAE:
- **Delete**: All sequence storage
- **Clear GPU**: `torch.cuda.empty_cache()`
- **Garbage collect**: `gc.collect()`

---

## Configuration

### Key Parameters:

- `n_batches_discovery`: Number of batches for Pass 0 (default: 50)
- `n_batches_fast_count`: Number of batches for fast dominance estimation (default: 10)
- `min_firing_count`: Minimum sequence firings for filtering (default: 80)
- `n_features_per_quantile`: Features to sample per quantile (default: 20)
- `n_high_for_explanation`: Sequences for explanation (default: 20)
- `n_high_for_evaluation`: Sequences for evaluation bins A and B (default: 40, split into 20+20)
- `n_low_for_contrast`: Sequences for bin C (default: 20)
- `max_new_tokens`: Token limit for explanations (default: 40)
- `explanation_word_limit`: Word limit for explanations (default: 15)
- `max_questions`: Ranking questions per feature (default: 20)
- `llm_provider`: LLM provider - "offline" (all runners use offline mode)
- `llm_model`: Model name (default: "mistralai/Mistral-7B-Instruct-v0.2" for offline)

---

## Example Run

```
Step 0: Loading model and SAE...
  ✓ Model: google/gemma-2-2b
  ✓ SAE: d_in=2304, d_sae=4096

Step 1: Pass 0 - Dominance Counting (50 batches)...
  ✓ Found 3194/4096 active features (78.0%)
  ✓ Total sequences processed: 1,600
  ✓ Dominance range: 0.000000 - 0.040093

Step 2: Filtering & Dominance-Based Quantile Sampling...
  ✓ Filtered: 798 features with ≥80 sequence firings
  ✓ Sampled: 80 features (20 per quantile)
    - Q1 (highest dominance): 20 features, dominance: 0.000299 - 0.040093
    - Q2: 20 features, dominance: 0.000180 - 0.000299
    - Q3: 20 features, dominance: 0.000093 - 0.000180
    - Q4 (lowest dominance): 20 features, dominance: 0.000000 - 0.000093

Step 3: Collection & 3-Bin Strategy...
  ✓ Collected sequences for 80 features
  ✓ Binned into 3 bins per feature

Step 4: Explanation Generation...
  ✓ Feature 1234: "Detects mentions of cats in descriptive contexts."
  ✓ Feature 5678: "Identifies mathematical operations..."
  ...

Step 5: 3-Way Ranking Evaluation...
  Token-based:
    ✓ Feature 1234: Perfect=0.65, Corr=0.72, Pairwise=0.80, Dist=0.35
    ✓ Feature 5678: Perfect=0.70, Corr=0.75, Pairwise=0.85, Dist=0.30
    ...
  Sentence-based:
    ✓ Feature 1234: Perfect=0.60, Corr=0.68, Pairwise=0.75, Dist=0.45
    ✓ Feature 5678: Perfect=0.65, Corr=0.72, Pairwise=0.80, Dist=0.40
    ...

Step 6: Results...
  ✓ Saved to /data/gavin/sae/benchmark/mono/dame/
  ✓ Created 4 metric plots
```

---

## Questions & Answers

**Q: Why dominance instead of frequency?**
A: Dominance captures average contribution percentage, which is more theoretically sound than simple firing frequency. It includes all token positions (even where feature doesn't fire).

**Q: Why 80 firing examples minimum?**
A: Ensures enough data for 3-bin strategy: 20 for explanation + 40 for evaluation (20 in bin_A, 20 in bin_B) + 20 for bin_C = 80 total. This allows 20 questions per feature (one from each bin).

**Q: Why 3 bins instead of 2?**
A: Enables ranking task (not just binary choice) and provides clearer hierarchy (A > B > C) for fair evaluation. Each bin has 20 sequences, and bin_A has higher activations than bin_B (ensured by sorting before splitting).

**Q: Why ranking task instead of binary MC?**
A: More challenging and informative. Tests fine-grained understanding of relative activation strengths.

**Q: Why 4 metrics?**
A: Each metric captures different aspects of ranking quality. Perfect ranking is strict, correlation is continuous, pairwise gives partial credit, rank distance measures error magnitude.

**Q: Why exclude explanation sequences from questions?**
A: Prevents data leakage. Questions should test generalization, not memorization of sequences used for explanation.

**Q: How is memory managed?**
A: Only processes selected features (not all), stores sequences only for selected features, and cleans up after each SAE.

---

## References

- **Change summary**: [`../v2change.md`](../v2change.md)
- **Main README**: [`README.md`](./README.md)
- **Collection stage**: `core/collection_stage.py`
- **Explanation stage**: `core/explanation_stage.py`
- **Evaluation stage**: `core/evaluation_stage.py`
- **Visualization**: `core/visualization.py`
