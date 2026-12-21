# V0 -- preregistered H3/H4 (AsPredicted #331220).
# Open in RStudio and run each section with Ctrl+Enter.

# 1. Setup and merged human/LLM data ----
# Locate the shared helpers (Rscript or RStudio).
script_dir <- local({
  args <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  candidates <- c("psycholinguistic-phenomena/scripts", "scripts", ".",
                  if (length(args)) dirname(sub("^--file=", "", args[1])))
  hits <- candidates[file.exists(file.path(candidates, "analysis_helpers.R"))]
  if (!length(hits)) stop("Set the working directory to the repository root.")
  normalizePath(hits[1], mustWork = TRUE)
})
source(file.path(script_dir, "analysis_helpers.R"), local = TRUE)
data <- prepare_v0_data()
out <- file.path(root, "results/human_acceptability_H3_H4", v0, model)
inspect <- c("submission_id", "item", "condition", "particle", "target", "rating",
             "sentence", "entropy", "allocation_disamb", "allocation_particle")
if (interactive()) View(data[, inspect], title = "Merged human and LLM data")

# 2. Preregistered H3/H4 ----
# Each predictor is tested SEPARATELY.
m_factors      <- fit("particle * target")                       # Model II
m_entropy_full <- fit("particle * target + entropy")             # Model I
m_entropy_only <- fit("entropy")                                 # Model III
m_disamb_full  <- fit("particle * target + allocation_disamb")   # Model I
m_disamb_only  <- fit("allocation_disamb")                        # Model III

preregistered <- rbind(
  compare_models("H3 entropy", m_factors, m_entropy_full),
  compare_models("H4 entropy", m_entropy_only, m_entropy_full),
  compare_models("H3 allocation", m_factors, m_disamb_full),
  compare_models("H4 allocation", m_disamb_only, m_disamb_full)
)
print(preregistered)
print(summary(m_entropy_full))
print(summary(m_disamb_full))

# H3: significant LRT indicates added explanatory value of attention.
# H4: significant LRT indicates added value of experimental factors.
# Nonsignificant H4 does not prove equivalence or explanatory sufficiency.

# 3. Diagnostics and results ----
prereg_models <- list(factors = m_factors, entropy_full = m_entropy_full,
                      entropy_only = m_entropy_only, disamb_full = m_disamb_full,
                      disamb_only = m_disamb_only)

prereg_fit <- model_diagnostics(prereg_models)
print(prereg_fit)

SAVE_RESULTS <- TRUE
if (SAVE_RESULTS) {
  pre <- file.path(out)
  dir.create(pre, recursive = TRUE, showWarnings = FALSE)
  write.csv(preregistered, file.path(pre, "H3_H4_tests.csv"), row.names = FALSE)
  write.csv(prereg_fit, file.path(pre, "model_fit.csv"), row.names = FALSE)
  capture.output(lapply(prereg_models, summary), file = file.path(pre, "models.txt"))
}
