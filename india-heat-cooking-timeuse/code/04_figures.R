# ==============================================================================
# 04_figures.R
# Generates 300-DPI econometric coefficient plots for Project 2:
#   - fig2_seasonal_heat_did_effects.png   (Pillar 1: Summer x High-Heat DiD)
#   - fig3_clean_cooking_time_dividend.png (Pillar 2: Clean Cooking Women's Time)
# ==============================================================================

t2 <- read.csv("output/tables/table2_heat_did_regressions.csv", stringsAsFactors = FALSE)
t3 <- read.csv("output/tables/table3_clean_cooking_regressions.csv", stringsAsFactors = FALSE)

dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)

navy  <- "#16365C"
teal  <- "#2B7A78"
coral <- "#D95F43"
lgray <- "#E5E7EB"

# ==============================================================================
# FIGURE 2: Pillar 1 — Seasonal Heat DiD (Summer Q2 x High-Heat District >=42 C)
# ==============================================================================
did <- t2[t2$Panel == "DiD (Binary >=42 C)", ]
did <- did[rev(seq_len(nrow(did))), ]

png("output/figures/fig2_seasonal_heat_did_effects.png", width = 2900, height = 1750, res = 300)
par(mar = c(5.8, 15.5, 4.2, 4.5), bg = "white", col.axis = "#222222", col.lab = "#222222", family = "sans")

y_pos <- seq_len(nrow(did))
xmin <- min(-5, min(did$CI95_Low)) - 5
xmax <- max(5, max(did$CI95_High)) + 16
cols <- ifelse(did$Beta_Minutes < 0, coral, navy)

plot(did$Beta_Minutes, y_pos, xlim = c(xmin, xmax), ylim = c(0.5, nrow(did) + 0.5),
     yaxt = "n", pch = 19, cex = 1.35, col = cols,
     xlab = "Differential Summer (Apr-Jun 2024) Change in Daily Minutes (High-Heat >=42 C vs. Cooler Districts)",
     ylab = "",
     main = "Pillar 1: Seasonal Heat DiD Effects on Daily Time Allocation (District & Sub-Round FE)",
     cex.main = 1.04, col.main = navy)
grid(nx = NULL, ny = NA, col = lgray, lty = 1)
abline(v = 0, col = "#444444", lty = 2, lwd = 1.4)
segments(did$CI95_Low, y_pos, did$CI95_High, y_pos, col = cols, lwd = 2.2)
points(did$Beta_Minutes, y_pos, pch = 19, cex = 1.35, col = cols)
axis(2, at = y_pos, labels = did$Outcome_and_Sample, las = 1, cex.axis = 0.88, tick = FALSE)

lbls <- sprintf("%+.1f min (SE=%.1f)", did$Beta_Minutes, did$SE_Clustered)
text(did$CI95_High + 1.0, y_pos, labels = lbls, pos = 4, cex = 0.80, col = "#222222", xpd = TRUE)

mtext("Note: MoSPI-weighted WLS with District FE, Sub-Round FE, Day-of-Week FE, demographics, and log MPCE.\nStandard errors clustered at the Census 2011 district level (~620+ districts). 95% confidence intervals shown.",
      side = 1, line = 4.4, cex = 0.72, col = "#555555", adj = 0)
dev.off()

# ==============================================================================
# FIGURE 3: Pillar 2 — Clean Cooking Fuel & Women's Daily Time Allocation
# ==============================================================================
cc <- t3[t3$Sample == "All Women (15-64)", ]
cc <- cc[rev(seq_len(nrow(cc))), ]

png("output/figures/fig3_clean_cooking_time_dividend.png", width = 2900, height = 1750, res = 300)
par(mar = c(5.8, 15.0, 4.2, 4.5), bg = "white", col.axis = "#222222", col.lab = "#222222", family = "sans")

y_pos <- seq_len(nrow(cc))
xmin <- min(-5, min(cc$CI95_Low)) - 5
xmax <- max(5, max(cc$CI95_High)) + 16
cols <- ifelse(cc$Beta_CleanCooking_Min < 0, teal, navy)

plot(cc$Beta_CleanCooking_Min, y_pos, xlim = c(xmin, xmax), ylim = c(0.5, nrow(cc) + 0.5),
     yaxt = "n", pch = 19, cex = 1.35, col = cols,
     xlab = "Daily Time Difference for Clean Cooking vs. Biomass Households (Minutes / Day, 95% CI)",
     ylab = "",
     main = "Pillar 2: Clean Cooking Energy Transition & Women's Time Use (Within-District FE)",
     cex.main = 1.04, col.main = navy)
grid(nx = NULL, ny = NA, col = lgray, lty = 1)
abline(v = 0, col = "#444444", lty = 2, lwd = 1.4)
segments(cc$CI95_Low, y_pos, cc$CI95_High, y_pos, col = cols, lwd = 2.2)
points(cc$Beta_CleanCooking_Min, y_pos, pch = 19, cex = 1.35, col = cols)
axis(2, at = y_pos, labels = cc$Outcome, las = 1, cex.axis = 0.88, tick = FALSE)

lbls <- sprintf("%+.1f min (SE=%.1f)", cc$Beta_CleanCooking_Min, cc$SE_Clustered)
text(cc$CI95_High + 1.0, y_pos, labels = lbls, pos = 4, cex = 0.80, col = "#222222", xpd = TRUE)

mtext("Note: Sample = Women age 15-64 on normal days. WLS with District FE, Sub-Round FE, Day-of-Week FE, log MPCE,\nmechanical washing, HH size, age, education, marital status & social group. SEs clustered by district.",
      side = 1, line = 4.4, cex = 0.72, col = "#555555", adj = 0)
dev.off()

cat("Saved Project 2 econometric coefficient plots in output/figures/\n")
