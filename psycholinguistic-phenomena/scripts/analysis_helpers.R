# Shared configuration, V0 data preparation and mixed-model functions.
# Sourcing this file alone does not read data or fit models.
root <- normalizePath(file.path(script_dir, ".."), mustWork = TRUE)
model <- "dbmdz--german-gpt2"
v0 <- "V0_human_original"
base_dir <- file.path(root, "data/metrics/aber_doch_design_variants")

prepare_v0_data <- function() {
  library(lme4)
  library(lmerTest)
  options(contrasts = c("contr.sum", "contr.poly"))

  human_file <- file.path(root, "data/raw/human_data/data_filtered_huege_14_12_2026.csv")
  llm_file <- file.path(base_dir, v0, model, "summary.csv")

  # 2. Human data ----
  human <- read.csv(human_file, fileEncoding = "UTF-8")
  conditions <- c("xab", "xad", "xnb", "xnd", "yab", "yad", "ynb", "ynd")
  human <- subset(human, condition %in% conditions & !is.na(rating))
  human$particle <- factor(ifelse(substr(human$condition, 3, 3) == "b", "aber", "doch"))
  human$target <- factor(ifelse(substr(human$condition, 2, 2) == "a", "AI", "NAI"))
  human$content <- factor(substr(human$condition, 1, 1)) # counterbalancing, x/y
  human$submission_id <- factor(human$submission_id)
  human$item <- factor(human$item)
  human$sentence <- paste(trimws(human$statement), trimws(human$denial))
  human$key <- paste(human$item, human$condition, sep = "::")
  stopifnot(nrow(human) > 0, is.numeric(human$rating), all(human$rating %in% 1:5),
            !anyNA(human[, c("submission_id", "item", "statement", "denial")]),
            !anyDuplicated(human[, c("submission_id", "item")]))

  print(aggregate(rating ~ particle + target, human, mean))

  # 3. LLM metrics: average across heads/layers ----
  llm <- read.csv(llm_file, fileEncoding = "UTF-8")
  stopifnot(identical(unique(as.character(llm$variant)), "V0_human_original"))
  llm <- subset(llm, region_type %in% c("particle", "disambiguation_onset"))
  required <- c("stimulus_id", "item", "condition", "particle_identity", "sentence",
                "denial_target", "region_type", "region_text", "region_start",
                "denial_start", "layer", "head", "attention_entropy_bits",
                "ai_mean_attention", "nai_mean_attention", "n_ai_tokens", "n_nai_tokens",
                "ai_share_of_clause_attention", "nai_share_of_clause_attention")
  stopifnot(nrow(llm) > 0, all(required %in% names(llm)), !anyNA(llm[, required]),
            all(llm$condition %in% conditions), all(llm$n_ai_tokens > 0),
            all(llm$n_nai_tokens > 0),
            !anyDuplicated(llm[, c("stimulus_id", "region_type", "layer", "head")]))

  # V0 is early-disambiguating: Er/Sie first, then aber/doch.
  d <- subset(llm, region_type == "disambiguation_onset")
  p <- subset(llm, region_type == "particle")
  stopifnot(nrow(d) > 0, nrow(p) > 0, all(d$region_text %in% c("Er", "Sie")),
            all(d$region_start == d$denial_start),
            all(p$region_text == p$particle_identity),
            all(llm$denial_target == ifelse(substr(llm$condition, 2, 2) == "a", "AI", "NAI")))

  # Confirm equal head/layer coverage for every stimulus and region.
  head_id <- paste(llm$layer, llm$head)
  coverage <- table(paste(llm$stimulus_id, llm$region_type), head_id)
  stopifnot(all(coverage == 1))

  # Mean weight PER TOKEN of the intended clause, not attention share.
  llm$target_attention <- ifelse(llm$denial_target == "AI",
                                 llm$ai_mean_attention, llm$nai_mean_attention)
  stopifnot(all(is.finite(llm$attention_entropy_bits)), all(is.finite(llm$target_attention)),
            all(is.finite(llm$ai_mean_attention)), all(is.finite(llm$nai_mean_attention)))
  # Shares are optional for the previous exploratory script; NOT model predictors.
  llm$target_share <- ifelse(llm$denial_target == "AI", llm$ai_share_of_clause_attention,
                             llm$nai_share_of_clause_attention)
  llm$nai_preference <- llm$nai_share_of_clause_attention - llm$ai_share_of_clause_attention
  stopifnot(all(is.finite(llm$target_share)), all(is.finite(llm$nai_preference)))
  means <- aggregate(cbind(attention_entropy_bits, target_attention,
                           target_share, nai_preference) ~ stimulus_id + region_type,
                     data = llm, FUN = mean)
  p <- subset(means, region_type == "particle")
  d <- subset(means, region_type == "disambiguation_onset")
  i <- match(p$stimulus_id, d$stimulus_id)
  stopifnot(!anyNA(i), setequal(p$stimulus_id, d$stimulus_id))

  # Three predictors in their original units (no z-scoring).
  metrics <- data.frame(stimulus_id = p$stimulus_id,
                        entropy = p$attention_entropy_bits,
                        allocation_disamb = d$target_attention[i],
                        allocation_particle = p$target_attention,
                        target_share = p$target_share,
                        nai_preference = p$nai_preference)
  meta <- unique(llm[, c("stimulus_id", "item", "condition", "sentence", "particle_identity")])
  stopifnot(!anyDuplicated(meta$stimulus_id))
  metrics <- merge(meta, metrics, by = "stimulus_id")
  metrics$key <- paste(metrics$item, metrics$condition, sep = "::")

  # 4. Merge human data and LLM metrics (one row per human rating) ----
  i <- match(human$key, metrics$key)
  stopifnot(!anyDuplicated(metrics$key), !anyNA(i), setequal(human$key, metrics$key),
            all(human$sentence == metrics$sentence[i]),
            all(as.character(human$particle) == metrics$particle_identity[i]))
  predictors <- c("entropy", "allocation_disamb", "allocation_particle")
  data <- cbind(human, metrics[i, c("stimulus_id", predictors,
                                   "target_share", "nai_preference")])
  stopifnot(nrow(data) == nrow(human), all(vapply(data[, predictors], sd, numeric(1)) > 0))
  print(c(trials = nrow(data), participants = nlevels(data$submission_id),
          stimuli = nrow(metrics)))
  data
}

# Original random effects and x/y counterbalancing control in all models.
# Use maximum likelihood for fixed-effect model comparisons.
fit <- function(fixed) {
  formula <- as.formula(paste("rating ~", fixed,
    "+ content + (1 + particle * target + content | submission_id) + (1 + content | item)"))
  lmer(formula, data = data, REML = FALSE, na.action = na.fail,
       control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 200000)))
}

# Shared helper for nested-model likelihood-ratio tests.
compare_models <- function(label, reduced, full) {
  stopifnot(nobs(reduced) == nobs(full), nobs(full) == nrow(data))
  a <- anova(reduced, full, refit = FALSE)
  data.frame(test = label, chisq = a[2, "Chisq"], df = a[2, "Df"],
             p = a[2, "Pr(>Chisq)"], delta_AIC = AIC(full) - AIC(reduced),
             delta_BIC = BIC(full) - BIC(reduced))
}

model_diagnostics <- function(models) {
  data.frame(model = names(models), AIC = sapply(models, AIC),
             BIC = sapply(models, BIC), singular = sapply(models, isSingular),
             converged = sapply(models, function(m) {
               isTRUE(m@optinfo$conv$opt == 0) && is.null(m@optinfo$conv$lme4$messages)
             }),
             rank_deficient = sapply(models, function(m) anyNA(fixef(m, add.dropped = TRUE))),
             row.names = NULL)
}
