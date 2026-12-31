#!/usr/bin/env Rscript
# hierscope: fit design-aware mixed models from a JSON spec written by rbridge.py
#   y ~ group + covariates [+ offset(log(offset))] + (1 | hs_unit) [+ (1 | hs_subunit)]
# Engines: lme4 (lmerTest for Gaussian Satterthwaite df), glmmTMB, brms.
# Output: one row per fixed-effect term (per replicate when spec$rep is set).
# With spec$bootstrap = B > 0, group-term rows also carry a parametric
# bootstrap likelihood-ratio test of the whole group factor (lrt, df_lrt,
# p_boot, n_boot, n_boot_attempted, n_boot_failed, n_boot_conv_warn,
# p_boot_converged, n_boot_retried, p_boot_first_attempt, observed_conv_warn).

rlib <- Sys.getenv("HIERSCOPE_RLIB")
if (nzchar(rlib)) .libPaths(c(rlib, .libPaths()))
suppressPackageStartupMessages(library(jsonlite))

nz <- function(x) !is.null(x) && length(x) > 0 && !is.na(x[1]) && nzchar(as.character(x[1]))

args <- commandArgs(trailingOnly = TRUE)
spec <- fromJSON(args[1])
d <- read.csv(spec$data, stringsAsFactors = FALSE)
level <- if (nz(spec$level)) spec$level else 0.95
zq <- qnorm(0.5 + level / 2)

y <- d[[spec$response]]
if (nz(spec$transform)) {
  y <- switch(spec$transform, log = log(y), log1p = log1p(y), stop("unknown transform"))
}
d$hs_y <- y
d$hs_unit <- factor(d$hs_unit)
use_sub <- isTRUE(spec$subunit)
if (use_sub) d$hs_subunit <- factor(d$hs_subunit)
if (isTRUE(spec$group)) d$hs_group <- factor(d$hs_group, levels = spec$group_levels)

fixed_terms <- function(with_group) {
  f <- if (with_group && isTRUE(spec$group)) "hs_group" else "1"
  if (length(spec$covariates) > 0) f <- paste(c(f, spec$covariates), collapse = " + ")
  if (nz(spec$offset)) f <- paste0(f, " + offset(log(", spec$offset, "))")
  f
}
# full and null (without group) formulas; the subunit effect can be switched off per replicate
if (isTRUE(spec$unit_by_group) && isTRUE(spec$group)) d$hs_unitgroup <- interaction(d$hs_unit, d$hs_group, drop = TRUE)
set_forms <- function(with_sub, with_ug = TRUE) {
  rand <- "(1 | hs_unit)"
  if (with_ug && isTRUE(spec$unit_by_group) && isTRUE(spec$group)) rand <- paste(rand, "+ (1 | hs_unitgroup)")
  if (with_sub) rand <- paste(rand, "+ (1 | hs_subunit)")
  form <<- as.formula(paste("hs_y ~", fixed_terms(TRUE), "+", rand))
  form0 <<- as.formula(paste("hs_y ~", fixed_terms(FALSE), "+", rand))
}
set_forms(use_sub)
no_sub_reps <- as.character(unlist(spec$no_subunit_reps))
no_ug_reps <- as.character(unlist(spec$no_unit_by_group_reps))
nsim <- if (nz(spec$bootstrap)) as.integer(spec$bootstrap) else 0L
seed0 <- if (nz(spec$seed)) as.integer(spec$seed) else 1L

fam_obj <- function(f, engine) {
  if (engine == "glmmTMB") {
    return(switch(f, gaussian = gaussian(), poisson = poisson(), nbinom2 = glmmTMB::nbinom2(),
                  nbinom1 = glmmTMB::nbinom1(), binomial = binomial(), beta = glmmTMB::beta_family(),
                  lognormal = glmmTMB::lognormal(), stop("family not supported by glmmTMB: ", f)))
  }
  if (engine == "brms") {
    return(switch(f, gaussian = gaussian(), poisson = poisson(), nbinom2 = brms::negbinomial(),
                  binomial = brms::bernoulli(), beta = brms::Beta(), lognormal = brms::lognormal(),
                  stop("family not supported by brms: ", f)))
  }
  switch(f, gaussian = gaussian(), poisson = poisson(), binomial = binomial(),
         stop("family needs glmmTMB or brms: ", f))
}

re_sd <- function(m, engine) {
  out <- c(sd_unit = NA_real_, sd_subunit = NA_real_)
  vc <- tryCatch({
    if (engine == "glmmTMB") glmmTMB::VarCorr(m)$cond else lme4::VarCorr(m)
  }, error = function(e) NULL)
  if (is.null(vc)) return(out)
  if (!is.null(vc[["hs_unit"]])) out["sd_unit"] <- attr(vc[["hs_unit"]], "stddev")[1]
  if (!is.null(vc[["hs_subunit"]])) out["sd_subunit"] <- attr(vc[["hs_subunit"]], "stddev")[1]
  out
}

# Parametric bootstrap likelihood-ratio test of the group factor: simulate
# nsim responses from the fitted null model (new random effects each time),
# refit null and full model by maximum likelihood, and compare LR statistics.
# p = (1 + #{LR* >= LR}) / (1 + valid refits); valid = finite statistic.
# A fit that fails or reports a convergence problem is repeated with other
# optimizers and the largest log-likelihood is kept (spec$boot_retry, default TRUE).
fit_ml <- function(f, data, opt = NULL) {
  engine <- spec$engine
  fam <- spec$family
  if (engine == "lme4" && fam == "gaussian") {
    ctrl <- if (is.null(opt)) lme4::lmerControl() else lme4::lmerControl(optimizer = opt)
    return(lme4::lmer(f, data = data, REML = FALSE, control = ctrl))
  }
  if (engine == "lme4") return(lme4::glmer(f, data = data, family = fam_obj(fam, "lme4"),
                                           control = lme4::glmerControl(optimizer = if (is.null(opt)) "bobyqa" else opt)))
  ctrl <- if (is.null(opt)) glmmTMB::glmmTMBControl() else
    glmmTMB::glmmTMBControl(optimizer = stats::optim, optArgs = list(method = opt))
  glmmTMB::glmmTMB(f, data = data, family = fam_obj(fam, "glmmTMB"), control = ctrl)
}

# alternative optimizers tried when a fit fails or reports a convergence problem
ALT_OPT <- if (spec$engine == "glmmTMB") c("BFGS") else c("Nelder_Mead", "nloptwrap")
boot_retry <- if (is.null(spec$boot_retry)) TRUE else isTRUE(spec$boot_retry)

PB_NA <- c(lrt = NA_real_, df_lrt = NA_real_, p_boot = NA_real_, n_boot = 0, n_boot_attempted = 0,
           n_boot_failed = 0, n_boot_conv_warn = 0, p_boot_converged = NA_real_, n_boot_retried = 0,
           p_boot_first_attempt = NA_real_, observed_conv_warn = NA_real_)

# TRUE when a fitted model reports a convergence problem: lme4 optimizer code or
# convergence-check messages (a boundary/singular fit, i.e. a variance estimated as
# zero, is not a convergence problem and is not counted), glmmTMB optimizer code or
# non-positive-definite Hessian.
conv_problem <- function(m) {
  if (inherits(m, "glmmTMB")) {
    return(!isTRUE(m$sdr$pdHess) || !identical(as.integer(m$fit$convergence), 0L))
  }
  msgs <- m@optinfo$conv$lme4$messages
  msgs <- msgs[!grepl("boundary (singular) fit", msgs, fixed = TRUE)]
  length(msgs) > 0 || !identical(as.integer(m@optinfo$conv$opt), 0L)
}

# Evaluate a fitting expression quietly: list(m, ll, bad) or NULL on error.
try_fit <- function(expr_fun) {
  warned <- FALSE
  msgs <- character(0)
  last_error <<- NA_character_
  m <- tryCatch(withCallingHandlers(expr_fun(), warning = function(w) {
    msgs <<- c(msgs, conditionMessage(w))
    if (grepl("converg|Hessian", conditionMessage(w), ignore.case = TRUE)) warned <<- TRUE
    invokeRestart("muffleWarning")
  }, message = function(m) invokeRestart("muffleMessage")),
  error = function(e) { last_error <<- conditionMessage(e); NULL })
  if (is.null(m)) return(NULL)
  ll <- tryCatch(as.numeric(logLik(m)), error = function(e) NA_real_)
  if (!is.finite(ll)) return(NULL)
  bad <- warned || isTRUE(tryCatch(conv_problem(m), error = function(e) TRUE))
  # glmmTMB: a non-positive-definite Hessian (typically a variance at the boundary) is reported
  # but not retried, because other optimizers reach the same optimum; optimizer failures are retried
  retry <- if (inherits(m, "glmmTMB")) !identical(as.integer(m$fit$convergence), 0L) else bad
  list(m = m, ll = ll, bad = bad, retry = retry, msgs = msgs)
}
last_error <- NA_character_

# Best of several fits of one model: the largest log-likelihood; it counts as converged when
# some fit without convergence problems reaches that log-likelihood (within 1e-3).
best_fit <- function(fits) {
  fits <- Filter(Negate(is.null), fits)
  if (length(fits) == 0) return(NULL)
  ll <- vapply(fits, function(x) x$ll, numeric(1))
  bad <- vapply(fits, function(x) x$bad, logical(1))
  b <- fits[[which.max(ll)]]
  b$bad <- !any(!bad & ll > max(ll) - 1e-3)
  b$retry <- FALSE
  b
}

# Fit model f to data d: default optimizer first, alternatives when that fails or warns.
robust_ml <- function(f, d, first = NULL) {
  f0 <- if (is.null(first)) try_fit(function() fit_ml(f, d)) else first
  if (!boot_retry || (!is.null(f0) && !f0$retry)) return(list(best = f0, first = f0, retried = FALSE))
  alts <- lapply(ALT_OPT, function(o) try_fit(function() fit_ml(f, d, o)))
  list(best = best_fit(c(list(f0), alts)), first = f0, retried = TRUE)
}

lr_of <- function(a, b) if (is.null(a) || is.null(b)) NA_real_ else max(2 * (a$ll - b$ll), 0)

pboot_group <- function(dd, seed) {
  if (!isTRUE(spec$group) || nsim < 1 || spec$engine == "brms") return(PB_NA)
  quiet <- function(expr) suppressWarnings(suppressMessages(expr))
  o1 <- robust_ml(form, dd)$best
  o0 <- robust_ml(form0, dd)$best
  if (is.null(o1) || is.null(o0)) stop("the observed full or null model could not be fitted")
  m1 <- o1$m
  m0 <- o0$m
  lr <- lr_of(o1, o0)
  dfl <- attr(logLik(m1), "df") - attr(logLik(m0), "df")
  set.seed(seed)
  ys <- quiet(simulate(m0, nsim = nsim))
  # one column per refit: LR (best optimizer), convergence problem, LR (default optimizer only), retried
  res <- vapply(seq_len(nsim), function(i) {
    y <- ys[[i]]
    d2 <- dd
    d2$hs_y <- y
    if (spec$engine == "lme4") {  # refit() reuses the model frame and is faster for the default optimizer
      a1 <- try_fit(function() lme4::refit(m1, y))
      b1 <- try_fit(function() lme4::refit(m0, y))
    } else {  # glmmTMB's refit re-evaluates the stored call, so refit explicitly
      a1 <- try_fit(function() fit_ml(form, d2))
      b1 <- try_fit(function() fit_ml(form0, d2))
    }
    ra <- robust_ml(form, d2, first = a1)  # a failed first fit (NULL) is repeated from scratch
    rb <- robust_ml(form0, d2, first = b1)
    st <- lr_of(ra$best, rb$best)
    bad <- if (is.finite(st)) as.numeric(ra$best$bad || rb$best$bad) else NA_real_
    c(st, bad, lr_of(a1, b1), as.numeric(ra$retried || rb$retried))
  }, numeric(4))
  stat <- res[1, ]
  warn <- res[2, ] > 0
  ok <- is.finite(stat)
  conv <- ok & !is.na(warn) & !warn
  pval <- function(s) if (length(s) == 0) NA_real_ else (1 + sum(s >= lr - 1e-8)) / (1 + length(s))
  first <- res[3, ]
  # p_boot uses every refit that returned a finite statistic; p_boot_converged only those
  # without convergence problems; p_boot_first_attempt the first attempt of each refit (with
  # the same observed fits). A run with boot_retry = FALSE gives the procedure without retry.
  # With no valid refit no p-value is returned.
  c(lrt = lr, df_lrt = dfl, p_boot = pval(stat[ok]), n_boot = sum(ok), n_boot_attempted = nsim,
    n_boot_failed = sum(!ok), n_boot_conv_warn = sum(ok & warn, na.rm = TRUE), p_boot_converged = pval(stat[conv]),
    n_boot_retried = sum(res[4, ] > 0), p_boot_first_attempt = pval(first[is.finite(first)]),
    observed_conv_warn = as.numeric(o1$bad || o0$bad))
}

se_check_on <- if (is.null(spec$se_check)) TRUE else isTRUE(spec$se_check)
main_retry <- if (is.null(spec$retry)) TRUE else isTRUE(spec$retry)
first_opt <- if (nz(spec$optimizer)) spec$optimizer else NULL

# Main (reported) fit of a frequentist engine with optimizer `opt` (NULL = engine default).
fit_main <- function(dd, opt = NULL) {
  engine <- spec$engine
  fam <- spec$family
  if (engine == "lme4" && fam == "gaussian") {
    ctrl <- if (is.null(opt)) lme4::lmerControl() else lme4::lmerControl(optimizer = opt)
    if (requireNamespace("lmerTest", quietly = TRUE)) return(lmerTest::lmer(form, data = dd, REML = TRUE, control = ctrl))
    return(lme4::lmer(form, data = dd, REML = TRUE, control = ctrl))
  }
  if (engine == "lme4") return(lme4::glmer(form, data = dd, family = fam_obj(fam, "lme4"),
                                           control = lme4::glmerControl(optimizer = if (is.null(opt)) "bobyqa" else opt)))
  ctrl <- if (is.null(opt)) glmmTMB::glmmTMBControl() else
    glmmTMB::glmmTMBControl(optimizer = stats::optim, optArgs = list(method = opt))
  glmmTMB::glmmTMB(form, data = dd, family = fam_obj(fam, "glmmTMB"), control = ctrl)
}

# First attempt with `first_opt`; when it fails or reports a convergence problem, the other
# optimizers are tried and the fit with the largest (restricted) log-likelihood is kept.
robust_main <- function(dd) {
  f0 <- try_fit(function() fit_main(dd, first_opt))
  err <- last_error
  if (!is.null(f0)) f0$opt <- if (is.null(first_opt)) "default" else first_opt
  if (!main_retry || (!is.null(f0) && !f0$retry)) {
    if (is.null(f0)) stop(err)
    return(f0)
  }
  alts <- lapply(ALT_OPT, function(o) {
    r <- try_fit(function() fit_main(dd, o))
    if (!is.null(r)) r$opt <- o
    r
  })
  fits <- Filter(Negate(is.null), c(list(f0), alts))
  if (length(fits) == 0) stop(paste("no optimizer could fit the model;", err))
  ll <- vapply(fits, function(x) x$ll, numeric(1))
  bad <- vapply(fits, function(x) x$bad, logical(1))
  # the same optimum (within 1e-3) may be reached by several optimizers: a fit without
  # convergence problems is preferred, because the others can report wrong standard errors
  top <- ll > max(ll) - 1e-3
  pick <- if (any(top & !bad)) which(top & !bad) else which(top)
  b <- fits[[pick[which.max(ll[pick])]]]
  b$retried <- TRUE
  b
}

# lme4 takes the standard errors of a GLMM from a finite-difference Hessian, which is
# occasionally wrong by two orders of magnitude when the optimizer stops early (the
# estimates and the log-likelihood are unaffected). The reported standard errors are compared
# with those from the RX factor of the fit; a GLMM whose standard errors disagree by more than
# a factor of two, or that still reports a convergence problem, is refitted with glmmTMB
# (the same model and Laplace approximation).
se_ratio <- function(m) {
  tryCatch({
    a <- suppressWarnings(summary(m)$coefficients[, 2])
    b <- sqrt(diag(as.matrix(stats::vcov(m, use.hessian = FALSE))))
    r <- as.numeric(a / b)
    if (all(is.finite(r))) r[which.max(abs(log(r)))] else NA_real_
  }, error = function(e) NA_real_)
}

check_glmm <- function(fm, dd) {
  fm$se_check <- "ok"
  if (spec$engine != "lme4" || spec$family == "gaussian" || !se_check_on) return(fm)
  r <- se_ratio(fm$m)
  if (!fm$bad && is.finite(r) && r > 0.5 && r < 2) return(fm)
  if (requireNamespace("glmmTMB", quietly = TRUE)) {
    g <- try_fit(function() glmmTMB::glmmTMB(form, data = dd, family = fam_obj(spec$family, "glmmTMB")))
    if (!is.null(g) && !g$bad && g$ll > fm$ll - 0.1 && all(is.finite(summary(g$m)$coefficients$cond[, 2]))) {
      g$opt <- "glmmTMB"
      g$retried <- TRUE
      g$se_check <- "refitted with glmmTMB"
      g$msgs <- c(fm$msgs, sprintf("lme4 standard errors unreliable (ratio to RX-based: %.3g); refitted with glmmTMB", r))
      return(g)
    }
  }
  # no usable glmmTMB fit: RX-based standard errors unless the two sources agree
  fm$se_check <- if (is.finite(r) && r > 0.5 && r < 2) "ok" else "RX-based"
  fm
}

fit_one <- function(dd, seed = seed0) {
  engine <- spec$engine
  fam <- spec$family
  res <- tryCatch({
    warn <- character(0)
    optimizer_used <- NA_character_
    main_bad <- NA
    se_note <- NA_character_
    m <- withCallingHandlers({
      if (engine != "brms") {
        fm <- check_glmm(robust_main(dd), dd)
        se_note <- fm$se_check
        warn <- c(warn, fm$msgs)
        if (isTRUE(fm$retried)) warn <- c(warn, paste("refitted with other optimizers; kept:", fm$opt))
        optimizer_used <- fm$opt
        main_bad <- fm$bad
        fm$m
      } else {
        b <- spec$brms
        prior_sd <- if (nz(b$prior_b_sd)) b$prior_b_sd else 1
        pri <- c(brms::set_prior(paste0("normal(0,", prior_sd, ")"), class = "b"),
                 brms::set_prior("student_t(3, 0, 1)", class = "sd"))
        if (!isTRUE(spec$group) && length(spec$covariates) == 0) pri <- pri[pri$class != "b", ]
        brms::brm(form, data = dd, family = fam_obj(fam, "brms"), prior = pri,
                  chains = if (nz(b$chains)) b$chains else 4, iter = if (nz(b$iter)) b$iter else 2000,
                  seed = if (nz(b$seed)) b$seed else 1, refresh = 0,
                  control = list(adapt_delta = if (nz(b$adapt_delta)) b$adapt_delta else 0.999),
                  backend = if (nz(b$backend)) b$backend else getOption("brms.backend", "rstan"))
      }
    }, warning = function(w) { warn <<- c(warn, conditionMessage(w)); invokeRestart("muffleWarning") })

    if (engine == "brms") {
      fe <- brms::fixef(m, probs = c(0.5 - level / 2, 0.5 + level / 2))
      draws <- as.data.frame(m)
      tab <- data.frame(term = rownames(fe), estimate = fe[, 1], se = fe[, 2], df = NA_real_,
                        statistic = NA_real_, p = NA_real_, lo = fe[, 3], hi = fe[, 4],
                        p_positive = sapply(rownames(fe), function(t) mean(draws[[paste0("b_", t)]] > 0)),
                        stringsAsFactors = FALSE)
      sds <- c(sd_unit = NA_real_, sd_subunit = NA_real_)
      vc <- brms::VarCorr(m)
      if (!is.null(vc$hs_unit)) sds["sd_unit"] <- vc$hs_unit$sd[1, 1]
      if (!is.null(vc$hs_subunit)) sds["sd_subunit"] <- vc$hs_subunit$sd[1, 1]
      rhat <- max(brms::rhat(m), na.rm = TRUE)
      singular <- NA
      conv <- is.finite(rhat) && rhat < 1.01
    } else {
      if (inherits(m, "glmmTMB")) {
        co <- summary(m)$coefficients$cond
        tab <- data.frame(term = rownames(co), estimate = co[, 1], se = co[, 2], df = NA_real_,
                          statistic = co[, 3], p = co[, 4], stringsAsFactors = FALSE)
        conv <- !isTRUE(main_bad)
        singular <- NA
      } else {
        co <- summary(m)$coefficients
        if (ncol(co) == 5) {  # lmerTest: Estimate, SE, df, t, p
          tab <- data.frame(term = rownames(co), estimate = co[, 1], se = co[, 2], df = co[, 3],
                            statistic = co[, 4], p = co[, 5], stringsAsFactors = FALSE)
        } else {  # lme4 lmer without lmerTest (t, no df) or glmer (z, p)
          if (identical(se_note, "RX-based")) {
            co[, 2] <- sqrt(diag(as.matrix(stats::vcov(m, use.hessian = FALSE))))
            co[, 3] <- co[, 1] / co[, 2]
            co <- co[, 1:3, drop = FALSE]
          }
          pcol <- if (ncol(co) >= 4) co[, 4] else 2 * pnorm(-abs(co[, 3]))
          tab <- data.frame(term = rownames(co), estimate = co[, 1], se = co[, 2], df = NA_real_,
                            statistic = co[, 3], p = pcol, stringsAsFactors = FALSE)
        }
        singular <- lme4::isSingular(m)
        # a singular (boundary) fit is reported in 'singular', not as a convergence failure
        conv <- !isTRUE(main_bad)
      }
      q <- ifelse(is.na(tab$df), zq, qt(0.5 + level / 2, pmax(tab$df, 1)))
      tab$lo <- tab$estimate - q * tab$se
      tab$hi <- tab$estimate + q * tab$se
      tab$p_positive <- NA_real_
      sds <- re_sd(m, if (inherits(m, "glmmTMB")) "glmmTMB" else engine)
    }
    tab$sd_unit <- sds["sd_unit"]
    tab$sd_subunit <- sds["sd_subunit"]
    pb <- if (nsim > 0) tryCatch(pboot_group(dd, seed), error = function(e) {
      warn <<- c(warn, paste("bootstrap failed:", conditionMessage(e)))
      PB_NA
    }) else NULL
    if (!is.null(pb)) {
      is_g <- startsWith(tab$term, "hs_group")
      for (k in names(pb)) tab[[k]] <- ifelse(is_g, pb[[k]], NA_real_)
    }
    tab$singular <- singular
    tab$converged <- conv
    tab$optimizer <- optimizer_used
    tab$se_check <- se_note
    tab$message <- paste(unique(warn), collapse = " | ")
    tab
  }, error = function(e) {
    r <- data.frame(term = NA_character_, estimate = NA_real_, se = NA_real_, df = NA_real_, statistic = NA_real_,
                    p = NA_real_, lo = NA_real_, hi = NA_real_, p_positive = NA_real_, sd_unit = NA_real_,
                    sd_subunit = NA_real_, stringsAsFactors = FALSE)
    if (nsim > 0) for (k in names(PB_NA)) r[[k]] <- PB_NA[[k]]
    r$singular <- NA
    r$converged <- FALSE
    r$optimizer <- NA_character_
    r$se_check <- NA_character_
    r$message <- paste("ERROR:", conditionMessage(e))
    r
  })
  res$engine <- spec$engine
  res$family <- fam
  res$n_obs <- nrow(dd)
  res$n_unit <- length(unique(dd$hs_unit))
  res
}

# rbind for data frames whose columns differ (missing columns are filled with NA)
rbind_fill <- function(lst) {
  cols <- unique(unlist(lapply(lst, names)))
  do.call(rbind, lapply(lst, function(x) {
    for (k in setdiff(cols, names(x))) x[[k]] <- NA
    x[cols]
  }))
}

if (nz(spec$rep)) {
  parts <- split(d, d[[spec$rep]])
  keys <- names(parts)
  out <- rbind_fill(lapply(seq_along(keys), function(i) {
    k <- keys[i]
    s <- suppressWarnings(as.integer(k))
    with_sub <- use_sub && !(k %in% no_sub_reps)
    set_forms(with_sub, !(k %in% no_ug_reps))
    r <- fit_one(droplevels(parts[[k]]), seed = seed0 + if (is.na(s)) i else s)
    r$rep <- k
    r$subunit_in_model <- with_sub
    r
  }))
} else {
  out <- fit_one(d)
  out$subunit_in_model <- use_sub
}
rownames(out) <- NULL
write.csv(out, spec$out, row.names = FALSE)
