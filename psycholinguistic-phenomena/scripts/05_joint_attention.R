# Do particle attention measures reproduce the human pattern in V0?
# Both predictors are measured at aber/doch.
# Locate the shared helpers (Rscript or RStudio).
script_dir <- local({
  args <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  candidates <- c("psycholinguistic-phenomena/scripts", "scripts", ".",
                  if (length(args)) dirname(sub("^--file=", "", args[1])))
  hits <- candidates[file.exists(file.path(candidates, "analysis_helpers.R"))]
  if (!length(hits)) stop("Set the working directory to the repository root.")
  normalizePath(hits[1], mustWork = TRUE)
})
source(file.path(script_dir, "exploratory_helpers.R"), local = TRUE)
data <- prepare_v0_data()
m_factors <- fit("particle * target")
m_disamb_full <- fit("particle * target + allocation_disamb")
null <- fit("1")
target_only <- fit("target")
target_llm <- fit("target + entropy + allocation_particle")
m_llm <- fit("entropy + allocation_particle")
full <- fit("particle * target + entropy + allocation_particle")
# Compare query positions directly, adjusting for the experimental design.
both_positions <- fit("particle * target + allocation_disamb + allocation_particle")
particle_only <- fit("particle * target + allocation_particle")
check_models(list(both_positions=both_positions, particle_only=particle_only, null=null, target=target_only, target_llm=target_llm,
                  attention=m_llm, factors=m_factors, full=full))
joint_tests <- tests(
  compare_models("Attention vs baseline", null, m_llm),
  compare_models("Attention beyond target", target_only, target_llm),
  compare_models("Attention beyond factors", m_factors, full),
  compare_models("Factors beyond attention", m_llm, full),
  compare_models("Particle allocation beyond pronoun and factors", m_disamb_full, both_positions),
  compare_models("Pronoun allocation beyond particle and factors", particle_only, both_positions))
print(coef(summary(m_llm)))

# Fixed effects only. Equal weight for each dialogue.
x <- data.frame(data[c("stimulus_id","particle","target")], Observed=data$rating,
                Attention=predict(m_llm, re.form=NA),
                Experimental=predict(m_factors, re.form=NA))
s <- aggregate(cbind(Observed,Attention,Experimental) ~ stimulus_id + particle + target, x, mean)
means <- aggregate(cbind(Observed,Attention,Experimental) ~ particle + target, s, mean)
print(means)
long <- reshape(means, varying=list(3:5), v.names="rating", timevar="source",
                times=names(means)[3:5], direction="long")
long$source <- factor(long$source, levels=names(means)[3:5])
g <- ggplot(long, aes(target,rating,colour=particle,group=particle)) +
  geom_line(linewidth=.9) + geom_point(size=3) + facet_wrap(~source) +
  labs(title="Do attention measures reproduce the rating differences?",
       subtitle="V0  |  In-sample fixed effects, equally weighted dialogues",
       x="Target",y="Mean rating",colour=NULL) + theme_minimal(base_size=13)
export("05_joint_attention", joint_tests, g)
