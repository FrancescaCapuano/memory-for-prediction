# Shared by 05-08. No prior analysis or fitted models required.
source(file.path(script_dir, "analysis_helpers.R"), local = TRUE)
library(ggplot2)

read_metric <- function(v, file = "summary.csv") {
  path <- file.path(base_dir, v, model, file)
  if (!file.exists(path)) stop("Missing metrics: ", path)
  x <- read.csv(path, fileEncoding = "UTF-8", stringsAsFactors = FALSE)
  stopifnot(nrow(x) > 0, identical(unique(x$variant), v))
  x
}

# One observation per stimulus and annotated word. Positive = more NAI per token.
words <- function(v) {
  x <- read_metric(v)
  x$bias <- x$nai_mean_attention - x$ai_mean_attention
  stopifnot(all(is.finite(x$bias)), !anyDuplicated(x[c("stimulus_id","region_type","layer","head")]))
  count <- table(paste(x$stimulus_id,x$region_type), paste(x$layer,x$head))
  stopifnot(all(count == 1))
  aggregate(bias ~ item + stimulus_id + sentence + particle_identity + region_type +
              region_start + region_end, x, mean)
}

# Average repeated contexts within item first, then compute paired item intervals.
item_ci <- function(x) {
  a <- aggregate(delta ~ item + comparison, x, mean)
  do.call(rbind, lapply(split(a, a$comparison), function(z) {
    n <- nrow(z)
    stopifnot(n >= 2)
    m <- mean(z$delta)
    h <- qt(.975, n-1) * sd(z$delta) / sqrt(n)
    data.frame(comparison = z$comparison[1], items = n, estimate = m,
               low = m-h, high = m+h)
  }))
}

export <- function(section, tab, plot) {
  dest <- file.path(root, "results", "exploratory", section, model)
  dir.create(dest, recursive = TRUE, showWarnings = FALSE)
  print(tab)
  if (interactive()) print(plot)
  write.csv(tab, file.path(dest, "results.csv"), row.names = FALSE)
  ggsave(file.path(dest, "figure.pdf"), plot, width = 10, height = 5.6)
  message(normalizePath(dest))
  invisible(dest)
}

# LRTs are exploratory. Each script adjusts its own family of comparisons.
tests <- function(...) {
  a <- do.call(rbind, list(...))
  a$p_holm <- p.adjust(a$p, "holm")
  a
}
check_models <- function(models) {
  d <- model_diagnostics(models)
  print(d)
  if (any(d$singular | !d$converged | d$rank_deficient))
    warning("Check model diagnostics before interpreting results.")
}
