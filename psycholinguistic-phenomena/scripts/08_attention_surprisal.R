# V0 exploratory analysis.
# Page 1: condition differences. Page 2: associations controlling for condition.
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
dest <- file.path(root, "results", "exploratory", "08_attention_surprisal", model)
dir.create(dest, recursive=TRUE, showWarnings=FALSE)
save_csv <- function(x, name) write.csv(x, file.path(dest,name), row.names=FALSE)

# 1. Particle = summed bits. Continuation = mean bits per model token.
tok <- read_metric(v0, "surprisal.csv")
stopifnot(!anyDuplicated(tok[c("stimulus_id","token_idx")]))
measure <- function(x) {
  particle <- x$char_end > x$particle_start & x$char_start < x$particle_end
  stopifnot(any(particle))
  post <- x$token_idx > max(x$token_idx[particle]) & x$token_region=="denial"
  lexical <- post & grepl("[[:alnum:]]", x$token_text)
  stopifnot(any(lexical), all(is.finite(x$surprisal_bits[particle | post])))
  data.frame(stimulus_id=x$stimulus_id[1],
             particle_bits=sum(x$surprisal_bits[particle]),
             post_bits=mean(x$surprisal_bits[lexical]),
             post_all=mean(x$surprisal_bits[post]))
}
sp <- do.call(rbind,lapply(split(tok,tok$stimulus_id),measure))
stopifnot(setequal(data$stimulus_id,sp$stimulus_id))
data[names(sp)[-1]] <- sp[match(data$stimulus_id,sp$stimulus_id),-1]

# 2. Compare aber - doch in AI and NAI. Equal weight per dialogue and item.
# Raw units in CSV. Only the plot reverses surprisal so higher = more expected.
vars <- c("rating","allocation_particle","particle_bits","post_bits","post_all")
labels <- c("Human ratings","Target attention per token","Particle predictability",
            "Continuation predictability","Continuation incl. punctuation")
stim <- aggregate(data[vars],data[c("item","target","particle","stimulus_id")],mean)
stopifnot(all(table(stim$item,stim$target,stim$particle)==2))
cells <- aggregate(stim[vars],stim[c("item","target","particle")],mean)
means <- aggregate(cells[vars],cells[c("target","particle")],mean)
save_csv(means,"condition_means.csv")
print(means)

# Paired item differences. These descriptive rating intervals do not model participants.
summarize_diff <- function(x) {
  ci <- qt(.975,length(x)-1)*sd(x)/sqrt(length(x))
  c(estimate=mean(x),low=mean(x)-ci,high=mean(x)+ci)
}
by_measure <- function(v) {
  grid <- with(cells,tapply(cells[[v]],list(item,target,particle),mean))
  ai <- grid[,"AI","aber"] - grid[,"AI","doch"]
  nai <- grid[,"NAI","aber"] - grid[,"NAI","doch"]
  values <- list(AI=ai, NAI=nai, main=(ai+nai)/2, interaction=nai-ai)
  data.frame(measure=v, contrast=names(values),
             t(vapply(values,summarize_diff,c(estimate=0,low=0,high=0))),row.names=NULL)
}
gaps <- do.call(rbind,lapply(vars,by_measure))
save_csv(gaps,"contrasts_raw.csv")
print(gaps)
# Main exploratory test: is the aber-doch surprisal gap different across targets?
# Sensitivity check: repeat with the older definition including punctuation.
test_interaction <- function(v) {
  grid <- with(cells,tapply(cells[[v]],list(item,target,particle),mean))
  d <- grid[,,"aber"]-grid[,,"doch"]
  z <- t.test(d[,"NAI"]-d[,"AI"])
  data.frame(measure=v,estimate=unname(z$estimate),low=z$conf.int[1],high=z$conf.int[2],
             t=unname(z$statistic),df=unname(z$parameter),p=z$p.value)
}
it <- rbind(test_interaction("post_bits"),test_interaction("post_all"))
it$p_holm <- p.adjust(it$p,"holm")
print(it)
save_csv(it,"surprisal_interactions.csv")

# 3. Across-condition patterns on separate scales.
plot_df <- subset(gaps,contrast %in% c("AI","NAI"))
plot_df$panel <- factor(plot_df$measure,levels=vars,labels=labels)
plot_df$sign <- ifelse(plot_df$measure %in% vars[3:5],-1,1)
p1 <- ggplot(plot_df,aes(contrast,estimate*sign,group=1)) +
  geom_hline(yintercept=0,linetype=2,colour="grey55") +
  geom_line(colour="#226675",linewidth=.8) +
  geom_pointrange(aes(ymin=pmin(sign*low,sign*high),ymax=pmax(sign*low,sign*high)),
                  colour="#226675") +
  facet_wrap(~panel,ncol=3,scales="free_y") +
  labs(title="Does the aber disadvantage shrink for NAI targets?",
       subtitle="Rising line = relative improvement for aber. Compare directions across panels, not magnitudes.",
       x="Target content",y="aber minus doch",
       caption=paste("Predictability = negative surprisal (particle: bits, continuation: bits/token).",
                     "Pointwise 95% intervals across items. Last panel uses the older token rule.",sep="\n")) +
  theme_minimal(base_size=12)

# 4. Conditional associations, same models and token definition as original 08.
att <- fit("particle * target + entropy + allocation_particle")
surp <- fit("particle * target + post_bits")
both <- fit("particle * target + entropy + allocation_particle + post_bits")
check_models(list(factors=m_factors, attention=att, surprisal=surp, both=both))
tab <- tests(compare_models("Surprisal beyond attention and factors",att,both),
             compare_models("Attention beyond surprisal and factors",surp,both))
print(tab)
save_csv(tab,"results.csv")
terms08 <- c("entropy","allocation_particle","post_bits")
b <- coef(summary(both))[terms08,,drop=FALSE]
scale08 <- sapply(data[!duplicated(data$stimulus_id),terms08],IQR)
est <- b[,"Estimate"]*scale08
half <- qt(.975,b[,"df"])*b[,"Std. Error"]*scale08
effects08 <- data.frame(measure=c("Entropy","Target attention","Post-particle surprisal"),
                        estimate=est,low=est-half,high=est+half)
save_csv(effects08,"conditional_effects.csv")
p2 <- ggplot(effects08,aes(estimate,measure)) +
  geom_vline(xintercept=0,linetype=2) +
  geom_pointrange(aes(xmin=low,xmax=high),orientation="y",colour="#146574") +
  labs(title="What predicts ratings after accounting for Particle x Target?",
       subtitle="Joint mixed model | 95% coefficient intervals | Original surprisal direction",
       x="Change in rating from the 25th to the 75th percentile",y=NULL,
       caption="A negative surprisal slope means more predictable continuations receive higher ratings.") +
  theme_minimal(base_size=13)
if (interactive()) { print(p1); print(p2) }
pdf(file.path(dest,"patterns_and_ratings.pdf"),width=11,height=6.5)
print(p1)
print(p2)
dev.off()
message(normalizePath(dest))
