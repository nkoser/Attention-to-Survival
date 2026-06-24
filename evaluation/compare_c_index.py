"""Statistical inference about correlated right-censored C-indices."""

import numpy

np = numpy

import scipy as sp
import scipy.stats


class CompareC:
    def __init__(self,
                 time: numpy.ndarray,
                 status: numpy.ndarray,
                 score_y: numpy.ndarray,
                 score_z: numpy.ndarray):
        self.time = np.asarray(time).astype(np.float64)
        self.status = np.asarray(status).astype(np.bool8)
        self.score_y = np.asarray(score_y).astype(np.float64)
        self.score_z = np.asarray(score_z).astype(np.float64)
        assert len(self.time) == len(self.status) == len(self.score_y) == len(self.score_z)
        self.nobs = len(self.time)
        self.grid = numpy.meshgrid(range(self.nobs), range(self.nobs))
        self.csign_result = self.csign()

    def sign(self, x):
        return numpy.sign(x)

    def csign(self):
        grid_i, grid_j = self.grid
        X_i = self.time[grid_i]
        X_j = self.time[grid_j]
        Censor_i = self.status[grid_i]
        Censor_j = self.status[grid_j]
        result = numpy.zeros_like(X_i, dtype='int64')

        result[(X_i > X_j) & Censor_j] = 1

        result[(X_i < X_j) & Censor_i] = -1

        mask = X_i == X_j
        result += mask * Censor_j
        result -= mask * Censor_i

        return result

    def TauXX(self):
        est_tXX = numpy.sum(self.csign_result ** 2)

        output = est_tXX / (self.nobs * (self.nobs - 1))
        return output

    def TauXY(self, scoreY):
        grid_i, grid_j = self.grid

        est_tXY = numpy.sum(self.csign_result * self.sign(scoreY[grid_i] - scoreY[grid_j]))

        output = est_tXY / (self.nobs * (self.nobs - 1))
        return output

    def VarTauXX(self):
        temp = self.csign_result ** 2
        temp_s1_j = numpy.sum(temp, axis=1) - numpy.diagonal(temp)
        temp_s3_j = numpy.sum(temp * temp, axis=1) - numpy.diagonal(temp * temp)

        temp_s1 = 4 * numpy.sum(temp_s1_j ** 2)
        temp_s3 = 2 * numpy.sum(temp_s3_j)
        temp_s2 = numpy.sum(temp_s1_j)

        temp_s2 = temp_s2 / (self.nobs * (self.nobs - 1)) * temp_s2 * (2 * self.nobs - 3) * (-2)

        output = (temp_s1 - temp_s3 + temp_s2) / (self.nobs * (self.nobs - 1) * (self.nobs - 2) * (self.nobs - 3))
        return output

    def VarTauXY(self, scoreY):
        grid_i, grid_j = self.grid

        # Vectorized computation of temp_s1_j and temp_s3_j
        temp = self.csign_result * self.sign(scoreY[grid_i] - scoreY[grid_j])
        temp_s1_j = numpy.sum(temp, axis=1) - numpy.diagonal(temp)
        temp_s3_j = numpy.sum(temp * temp, axis=1) - numpy.diagonal(temp * temp)

        temp_s1 = 4 * numpy.sum(temp_s1_j * temp_s1_j)
        temp_s3 = 2 * numpy.sum(temp_s3_j)
        temp_s2 = numpy.sum(temp_s1_j)

        temp_s2 = (temp_s2 / (self.nobs * (self.nobs - 1))) * temp_s2 * (2 * self.nobs - 3) * (-2)

        output = (temp_s1 - temp_s3 + temp_s2) / (self.nobs * (self.nobs - 1) * (self.nobs - 2) * (self.nobs - 3))
        return output

    def CovTauXXXY(self, scoreY):
        grid_i, grid_j = self.grid

        csign_output = self.csign_result
        temp_XX = csign_output ** 2
        temp_XY = csign_output * self.sign(scoreY[grid_i] - scoreY[grid_j])

        temp_sXX_j = numpy.sum(temp_XX, axis=1) - numpy.diagonal(temp_XX)
        temp_sXY_j = numpy.sum(temp_XY, axis=1) - numpy.diagonal(temp_XY)
        prod_XXXY = temp_XX * temp_XY
        temp_sXXXY_j = numpy.sum(prod_XXXY, axis=1) - numpy.diagonal(prod_XXXY)

        temp_s1 = 4 * numpy.sum(temp_sXX_j * temp_sXY_j)
        temp_s3 = 2 * numpy.sum(temp_sXXXY_j)
        temp_s2 = numpy.sum(temp_sXX_j)
        temp_s4 = numpy.sum(temp_sXY_j)

        output = (temp_s1 - temp_s3 + (2 * self.nobs - 3) * (-2) * temp_s2 * temp_s4 / (self.nobs * (self.nobs - 1))) / (self.nobs * (self.nobs - 1) * (self.nobs - 2) * (self.nobs - 3))
        return output

    def CovTauXYXZ(self):
        grid_i, grid_j = self.grid
        csign_result = self.csign_result
        temp_XY = csign_result * self.sign(self.score_y[grid_i] - self.score_y[grid_j])
        temp_XZ = csign_result * self.sign(self.score_z[grid_i] - self.score_z[grid_j])

        temp_sXY_j = numpy.sum(temp_XY, axis=1) - numpy.diagonal(temp_XY)
        temp_sXZ_j = numpy.sum(temp_XZ, axis=1) - numpy.diagonal(temp_XZ)
        prod_XYXZ = temp_XY * temp_XZ
        temp_sXYXZ_j = numpy.sum(prod_XYXZ, axis=1) - numpy.diagonal(prod_XYXZ)

        temp_s1 = 4 * numpy.sum(temp_sXY_j * temp_sXZ_j)
        temp_s3 = 2 * numpy.sum(temp_sXYXZ_j)
        temp_s2 = numpy.sum(temp_sXY_j)
        temp_s4 = numpy.sum(temp_sXZ_j)

        output = (temp_s1 - temp_s3 + (2 * self.nobs - 3) * (-2) * temp_s2 * temp_s4 / (self.nobs * (self.nobs - 1))) / (self.nobs * (self.nobs - 1) * (self.nobs - 2) * (self.nobs - 3))
        return output

    def estimate_concordance(self, scores):
        t11 = self.TauXX()
        t12 = self.TauXY(scores)

        concordance = (1.0 + t12 / t11) / 2.0

        return concordance

    def _compute_vardiff(self):
        t11 = self.TauXX()
        t12 = self.TauXY(self.score_z)
        t13 = self.TauXY(self.score_y)
        var_t11 = self.VarTauXX()
        var_t12 = self.VarTauXY(self.score_z)
        var_t13 = self.VarTauXY(self.score_y)
        cov_t1112 = self.CovTauXXXY(self.score_z)
        cov_t1113 = self.CovTauXXXY(self.score_y)
        cov_t1213 = self.CovTauXYXZ()

        _v2 = np.asarray([1 / t11, -t12 / t11 ** 2])
        _m = np.asarray([[var_t12, cov_t1112], [cov_t1112, var_t11]])
        est_varCxy = np.matmul(_v2, np.matmul(_m, _v2)) / 4.0

        _v3 = np.asarray([1 / t11, -t13 / t11 ** 2])
        _m = np.asarray([[var_t13, cov_t1113], [cov_t1113, var_t11]])
        est_varCxz = np.matmul(_v3, np.matmul(_m, _v3)) / 4.0

        _m = np.asarray([[cov_t1213, cov_t1112], [cov_t1113, var_t11]])
        est_cov = np.matmul(_v2, np.matmul(_m, _v3)) / 4.0

        est_vardiff_c = est_varCxy + est_varCxz - 2 * est_cov

        return est_vardiff_c, est_varCxy, est_varCxz, est_cov


def compare_concordance(time, status, score_y, score_z):
    comparator = CompareC(time, status, score_y, score_z)
    concordance_y = comparator.estimate_concordance(comparator.score_y)
    concordance_z = comparator.estimate_concordance(comparator.score_z)

    diff = concordance_y - concordance_z

    vardiff, var_y, var_z, cov = comparator._compute_vardiff()

    zscore = diff / np.sqrt(vardiff)

    pval = 2 * (1.0 - sp.stats.norm.cdf(np.abs(zscore)))

    return concordance_y, concordance_z, diff, zscore, pval