# When does the relative NAI preference for aber emerge and persist?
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
regions <- c("pre_particle","particle","post_particle","denial_end")
profile <- function(v) {
  w <- words(v)
  p <- subset(w,region_type=="particle")
  # Pair identical dialogues after removing only the annotated particle.
  p$key <- paste(p$item,substr(p$sentence,1,p$region_start),
                 substring(p$sentence,p$region_end+1),sep="|")
  stopifnot(all(table(p$key,p$particle_identity)==1),
            setequal(p$particle_identity,c("aber","doch")))
  a <- which(p$particle_identity=="aber")
  d <- which(p$particle_identity=="doch")
  d <- d[match(p$key[a],p$key[d])]
  per_word <- lapply(regions,function(r) {
    z <- subset(w,region_type==r)
    val <- z$bias[match(p$stimulus_id,z$stimulus_id)]
    stopifnot(all(is.finite(val)))
    delta <- val[a]-val[d]
    if (r=="pre_particle" && max(abs(delta))>1e-6)
      warning(v, ": pre-particle differences exceed tolerance. Check identical prefixes.")
    data.frame(item=p$item[a], comparison=r, delta=delta)
  })
  tab <- item_ci(do.call(rbind,per_word))
  tab$version <- v
  tab
}
versions <- c(v0,"V2_ohne_Genushinweis","V3_mit_wollen","V3b","V3c")
tab <- do.call(rbind,lapply(versions,profile))
tab$comparison <- factor(tab$comparison,levels=regions,
                         labels=c("Before","Particle","Next","End"))
tab <- tab[order(tab$version,tab$comparison),]
g <- ggplot(tab,aes(comparison,estimate,group=1)) +
  geom_hline(yintercept=0,linetype=2) + geom_line(colour="#146574") +
  geom_pointrange(aes(ymin=low,ymax=high),colour="#146574") +
  facet_wrap(~version,ncol=3) +
  labs(title="When does aber shift attention toward NAI relative to doch?",
       subtitle="Positive values favour NAI more for aber  |  Pointwise 95% item intervals",
       x="Annotated position",y="(NAI - AI) for aber minus doch") +
  theme_minimal(base_size=12)
export("07_timecourse",tab,g)
