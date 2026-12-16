library("ggplot2")
library("lme4")
library("lmerTest")
rm(list=ls())

data <- read.csv("data_filtered_huege_14_12_2026.csv")

xtabs(~item,data)
xtabs(~submission_id,data)
xtabs(~submission_id+item,data)

pdf("all_RTs.pdf")
with(data, plot(reactionTimeMs, col=submission_id))
dev.off()

data <-subset(data,
              condition %in% c("xab", "xad", "xnb", "xnd",
                               "yab", "yad", "ynb", "ynd"))


data$content  <-  ifelse(data$condition %in% c("xab", "xad", "xnb", "xnd"), "one", "two")
data$at_issueness  <-  ifelse(data$condition %in% c("xab", "xad", "yab", "yad"), "ais", "nai")
data$particle  <-  ifelse(data$condition %in% c("xab", "xnb", "yab", "ynb"), "aber", "doch")

data <- subset(data, !is.na(data$rating))

ggplot(
  data,
  aes(x = at_issueness, y = rating, fill = content)
) +
  stat_summary(
    fun = mean,
    geom = "bar",
    position = position_dodge(width = 0.9)
  ) +
  stat_summary(
    fun.data = mean_se,
    geom = "errorbar",
    position = position_dodge(width = 0.9),
    width = 0.2
  ) +
  facet_wrap(vars(particle), nrow=1) +
  labs(
    title = "Ratings",
    x = "At issueness",
    y = "Mean rating (+/- SE)",
    fill = "Content"
  ) +
  theme_minimal(base_size = 24) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  labs(title = NULL) 
ggsave("bars.pdf")

m0<-lmer(rating~particle*content*at_issueness
      +(1+content*particle*at_issueness|submission_id)
      +(1+content|item),
      data=data)
summary(m0)

sink("lmer.txt")
summary(m0)
sink()
