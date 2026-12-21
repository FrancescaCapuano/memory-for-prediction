# Does adding aber or doch change attention at the next shared word?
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
pairs_v <- c(V0_human_original="V1_ohne_Partikel", V3_mit_wollen="V4_lexikalisch",
             V3b="V4b", V3c="V4c")
compare_pair <- function(v) {
  w <- words(v)
  a <- subset(w, region_type=="particle")
  b <- subset(w, region_type=="post_particle")
  j <- match(a$stimulus_id,b$stimulus_id)
  stopifnot(!anyNA(j), all(a$region_end < b$region_start[j]))
  # Delete particle and following whitespace. Offsets in 02 are zero-based.
  left <- substr(a$sentence,1,a$region_start)
  right <- substring(a$sentence,b$region_start[j]+1)
  stopifnot(all(trimws(substr(a$sentence,a$region_end+1,b$region_start[j]))==""))
  key <- function(i,s,pos,end) paste(i,s,pos,end,sep="|")
  start <- nchar(left)
  k <- key(a$item,paste0(left,right),start,start+b$region_end[j]-b$region_start[j])
  ref <- words(pairs_v[[v]])
  ref$key <- key(ref$item,ref$sentence,ref$region_start,ref$region_end)
  # Several annotations may designate the same word.
  ref <- aggregate(bias ~ key, ref, mean)
  idx <- match(k,ref$key)
  ok <- !is.na(idx)
  if (any(!ok)) warning(v, ": missing exact baseline for ",sum(!ok),
                         " rows. Only matched pairs are used. See coverage.csv.")
  coverage <- data.frame(version=v,item=a$item,id=a$stimulus_id,matched=ok,
                         word=substr(right,1,b$region_end[j]-b$region_start[j]))
  keep <- ok & (duplicated(k,fromLast=TRUE) | duplicated(k))
  coverage$used <- keep
  if (!any(keep)) return(list(result=NULL,coverage=coverage))
  stopifnot(setequal(a$particle_identity[keep],c("aber","doch")),
            all(table(k[keep],a$particle_identity[keep])==1))
  x <- data.frame(item=a$item,comparison=a$particle_identity,
                  delta=b$bias[j]-ref$bias[idx])
  tab <- item_ci(x[keep,])
  tab$pair <- paste(v,"vs",pairs_v[[v]])
  tab$matched_rows <- sum(keep)
  tab$total_rows <- nrow(a)
  list(result=tab,coverage=coverage)
}
res <- lapply(names(pairs_v),compare_pair)
tab <- do.call(rbind,lapply(res,"[[","result"))
audit <- do.call(rbind,lapply(res,"[[","coverage"))
stopifnot(!is.null(tab))
g <- ggplot(tab,aes(estimate,pair,colour=comparison)) +
  geom_vline(xintercept=0,linetype=2) +
  geom_pointrange(aes(xmin=low,xmax=high),position=position_dodge(width=.45),orientation="y") +
  labs(title="What changes when the particle is present?",
       subtitle="First shared word after the slot  |  Paired 95% item intervals",
       x="Change in NAI minus AI mean weight per token relative to omission",y=NULL,colour=NULL) +
  theme_minimal(base_size=12)
dest <- export("06_particle_presence",tab,g)
write.csv(audit,file.path(dest,"coverage.csv"),row.names=FALSE)
