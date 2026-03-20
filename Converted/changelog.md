# 📝 Changelog - EEG Transformer Optimizations

Este changelog documenta as melhorias implementadas para superar a barreira de **F1_validation 0.65**. Focamos em correções de erros críticos no processamento de EEG, estabilização do treinamento de Transformers e novas técnicas de arquitetura/augmentation.

## 🔴 Correções de Problemas Críticos (Impacto Alto)

- **[FIX] Normalização Z-Score per-Channel**: Adicionada normalização estatística trial-by-trial em `EEGDataset`. O EEG bruto (microvolts) agora é escalonado corretamente, eliminando bias de amplitude entre eletrodos e sujeitos.
- **[FIX] FFN Triple Dropout**: Removida a aplicação redundante de dropout (3x) no Feed-Forward Network. O sinal agora mantém integridade suficiente para facilitar a convergência.
- **[FIX] Convergência de Gradientes (AMP/BFloat16)**: Corrigido erro de mismatch de dtypes no cálculo da Loss e na fusão спектral. Agora todos os cálculos de critério ocorrem em `float32` para estabilidade máxima.
- **[FIX] Conv1d Initialization**: Ajustada a inicialização Kaiming para `nonlinearity="linear"` nos encoders convolucionais, alinhando com as ativações GELU.

## 🧠 Melhorias de Arquitetura e Modelagem

- **[NEW] Multi-Scale Temporal Patching**: O front-end convolucional agora possui ramos paralelos para ritmos rápidos (Beta/Gamma) e lentos (Mu/Alpha), capturando features oscilatórias mais ricas sem aumentar o custo quadrático da attention.
- **[NEW] Band-Power spectral Fusion**: Adicionado o módulo `band_power_features.py` que extrai potência em faixas θ/α/μ/β/γ via FFT e as funde com os embeddings do Transformer.
- **[NEW] EMA (Exponential Moving Average)**: Implementado `ema.py` que mantém uma "média suave" dos pesos. O modelo EMA é usado para validação e teste, resultando em previsões mais estáveis e generalistas.
- **[ARCH] Redução de Overfitting**:
  - Modelo reduzido para `d_model=256`, `nhead=8`, `layers=4`.
  - Ativado `HIERARCHICAL=false` (classificação flat 3-classes) como baseline mais robusto.

## 🌊 Data Augmentation e Estratégia de Treino

- **[AUG] 5 Técnicas EEG-Specific**:
  1. **Channel Dropout**: Zera canais aleatórios.
  2. **Frequency Masking**: Mascara bandas no domínio da frequência.
  3. **Time Shift**: Jitter temporal circular.
  4. **Segmentation & Recombination**: Mixup temporal entre trials da mesma classe.
  5. **Sliding Window**: Treino em sub-janelas (ex: 700/800 samples) para aumentar dataset sem "sujar" os dados.
- **[STRAT] LR Linear Warmup**: Adicionado warmup (5% das epochs) para estabilizar a attention antes do decaimento Cosine.
- **[STRAT] Leave-K-Subjects-Out CV**: Implementada validação cruzada inter-sujeito para estimativa real de generalização em BCI.
- **[PARAM] Regularização**: Aumentado `Weight Decay` para 1e-3 e reduzido `Label Smoothing` para 0.05.

## 🔧 Estabilidade Técnica

- **[EMA] Integer Type Safety**: EMA agora identifica e copia automaticamente contadores e tensores `Long/Int` em vez de tentar calculá-los, evitando erros de cast.
- **[VRAM] Zero-Copy Subsets**: Refatorado o pipeline de loaders para usar `Subsets` e tensores diretamente na GPU, economizando RAM do sistema.

---
*Implementado com sucesso em 20 de Março de 2026.*
