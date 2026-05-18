
"""
Advanced Composite Beam Analysis Framework (Vasiliev Theory)
------------------------------------------------------------
Implementation of variational mechanics for thin-walled composite beams
incorporating shear lag, warping effects, and tapered geometry analysis.
Based on anisotropic beam theory.

Key Capabilities:
- Classical Lamination Theory (CLT) integration
- Full 6x6 Compliance Matrix generation with warping terms
- Tapered wing analytical solution (Coupled Bending-Shear)
- Shear flow distribution visualization

GÜNCELLEME (Stress Recovery):
- sigma_1, sigma_2, tau_12  : Malzeme ekseninde (fiber yönü) gerilmeler
- sigma_x, sigma_y, tau_xy  : Global (kesit) ekseninde gerilmeler
- Vasiliev yayılı yük formülasyonu (N_P) KORUNDU
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
import math


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
class Node:
    """Kanat kesitindeki bir köşe noktası (x, y)."""

    def __init__(self, id, x, y):
        self.id = id
        self.x = x
        self.y = y

    def __repr__(self):
        return f"Node({self.id}, {self.x:.3f}, {self.y:.3f})"


class Segment:
    """İki node arasındaki yapısal eleman (Kabuk veya Spar)."""

    def __init__(self, id, node1, node2, thickness, material, type="skin"):
        self.id = id
        self.node1 = node1
        self.node2 = node2
        self.thickness = thickness
        self.material = material  # A, B, D matrisi objesi
        self.type = type  # "skin" veya "spar"

        # Geometrik Özellikler
        self.length = np.sqrt((node2.x - node1.x) ** 2 + (node2.y - node1.y) ** 2)
        self.angle = np.arctan2(node2.y - node1.y, node2.x - node1.x)

        # Sonuçlar buraya yazılacak
        self.shear_flow = 0.0
        self.aerodynamic_load = 0.0  # N_q katkısı için

        # -------------------------------------------------------
        # YENİ: Segment üzerindeki gerilmeler (stress recovery)
        # Global eksen: sigma_x, sigma_y, tau_xy
        # Malzeme (fiber) ekseni: sigma_1, sigma_2, tau_12
        # -------------------------------------------------------
        self.sigma_x  = 0.0
        self.sigma_y  = 0.0
        self.tau_xy   = 0.0
        self.sigma_1  = 0.0
        self.sigma_2  = 0.0
        self.tau_12   = 0.0

    def get_midpoint(self):
        return (self.node1.x + self.node2.x) / 2, (self.node1.y + self.node2.y) / 2


class Cell:
    """Segmentlerden oluşan kapalı alan (Hücre)."""

    def __init__(self, id, segments):
        self.id = id
        self.segments = segments  # Segment objeleri listesi
        self.area = self._calculate_area()
        self.shear_circuit = 0.0  # N0 (Redundant flow)

    def _calculate_area(self):
        # DAHA AKILLI ALAN HESABI (Node Takibi Yapar)
        x = [self.segments[0].node1.x, self.segments[0].node2.x]
        y = [self.segments[0].node1.y, self.segments[0].node2.y]
        current_node = self.segments[0].node2

        for i in range(1, len(self.segments)):
            seg = self.segments[i]
            if seg.node1 == current_node:
                next_node = seg.node2
            elif seg.node2 == current_node:
                next_node = seg.node1
            else:
                next_node = seg.node2

            x.append(next_node.x)
            y.append(next_node.y)
            current_node = next_node

        xa = np.array(x[:-1])
        ya = np.array(y[:-1])
        return 0.5 * np.abs(np.dot(xa, np.roll(ya, 1)) - np.dot(ya, np.roll(xa, 1)))


def robust_integration(y, x):
    """
    Performs cumulative trapezoidal integration and returns the final value.
    Handles single-point edge cases safely.
    """
    if len(x) < 2:
        return 0.0
    return cumulative_trapezoid(y, x, initial=0)[-1]


# =============================================================================
# MODULE 1: CONSTITUTIVE MODELING (CLT)
# =============================================================================
class CompositeMaterialSolver:
    """
    Handles micromechanical properties and Classical Lamination Theory (CLT)
    calculations for the laminate stack.
    """

    def __init__(self, E1, E2, G12, v12, ply_thickness):
        self.E1 = E1
        self.E2 = E2
        self.G12 = G12
        self.v12 = v12
        self.t_ply = ply_thickness

        # Minor Poisson's Ratio
        self.v21 = self.v12 * self.E2 / self.E1

        # Reduced Stiffness Matrix (Q) elements
        denom = 1 - self.v12 * self.v21
        self.Q11 = self.E1 / denom
        self.Q22 = self.E2 / denom
        self.Q12 = self.v12 * self.E2 / denom
        self.Q66 = self.G12

        # YENİ: Stress recovery için Q_bar listesi
        # Her çağrıda compute_membrane_stiffness günceller
        # Format: [(angle_deg, Q_bar_3x3), ...]
        self.Q_bar_list = []

    def _compute_Q_bar(self, angle_deg):
        """
        Tek bir katman için dönüştürülmüş rijitlik matrisi Q̄ hesaplar.

        Fiziksel Anlam:
        --------------
        Fiber açısı θ olan bir katmanın global eksendeki rijitliği.
        Tensor rotasyon dönüşümü: Q̄ = T^{-1} * Q * T^{-T}

        Vasiliev, Advanced Mechanics of Composite Materials,
        Bölüm 3.4 - Dönüştürülmüş Rijitlik Matrisi
        """
        rad = math.radians(angle_deg)
        c = np.cos(rad)
        s = np.sin(rad)
        c2, s2 = c ** 2, s ** 2
        c4, s4 = c ** 4, s ** 4

        Q11_b = self.Q11 * c4 + self.Q22 * s4 + 2 * (self.Q12 + 2 * self.Q66) * s2 * c2
        Q12_b = (self.Q11 + self.Q22 - 4 * self.Q66) * s2 * c2 + self.Q12 * (c4 + s4)
        Q22_b = self.Q11 * s4 + self.Q22 * c4 + 2 * (self.Q12 + 2 * self.Q66) * s2 * c2
        Q16_b = (self.Q11 - self.Q12 - 2 * self.Q66) * s * c ** 3 - (
                    self.Q22 - self.Q12 - 2 * self.Q66) * s ** 3 * c
        Q26_b = (self.Q11 - self.Q12 - 2 * self.Q66) * s ** 3 * c - (
                    self.Q22 - self.Q12 - 2 * self.Q66) * s * c ** 3
        Q66_b = (self.Q11 + self.Q22 - 2 * self.Q12 - 2 * self.Q66) * s2 * c2 + self.Q66 * (s4 + c4)

        Q_bar = np.array([
            [Q11_b, Q12_b, Q16_b],
            [Q12_b, Q22_b, Q26_b],
            [Q16_b, Q26_b, Q66_b]
        ])
        return Q_bar

    def compute_membrane_stiffness(self, layup_angles):
        """
        Calculates the membrane stiffness matrix (B-Matrix, Vasiliev notation).
        Returns a 3x3 matrix [N/m].
        Notation: Vasiliev B_ij = Kollar A_ij
        B_ij = Σ Q̄_ij(θ_k) * t_ply  (her katman için toplam)
        """
        A = np.zeros((3, 3))
        dz = self.t_ply
        self.Q_bar_list = []  # Her çağrıda sıfırla ve yeniden doldur

        for angle in layup_angles:
            rad = math.radians(angle)
            c = np.cos(rad)
            s = np.sin(rad)
            c2, s2 = c ** 2, s ** 2
            c4, s4 = c ** 4, s ** 4

            # Transformed Reduced Stiffness (Q_bar)
            Q11_b = self.Q11 * c4 + self.Q22 * s4 + 2 * (self.Q12 + 2 * self.Q66) * s2 * c2
            Q12_b = (self.Q11 + self.Q22 - 4 * self.Q66) * s2 * c2 + self.Q12 * (c4 + s4)
            Q22_b = self.Q11 * s4 + self.Q22 * c4 + 2 * (self.Q12 + 2 * self.Q66) * s2 * c2
            Q16_b = (self.Q11 - self.Q12 - 2 * self.Q66) * s * c2 * c - (
                        self.Q22 - self.Q12 - 2 * self.Q66) * s2 * s * c  # Adjusted logic
            # Recalculating Q16/Q26 explicit terms for clarity
            Q16_b = (self.Q11 - self.Q12 - 2 * self.Q66) * s * c ** 3 - (
                        self.Q22 - self.Q12 - 2 * self.Q66) * s ** 3 * c
            Q26_b = (self.Q11 - self.Q12 - 2 * self.Q66) * s ** 3 * c - (
                        self.Q22 - self.Q12 - 2 * self.Q66) * s * c ** 3
            Q66_b = (self.Q11 + self.Q22 - 2 * self.Q12 - 2 * self.Q66) * s2 * c2 + self.Q66 * (s4 + c4)

            # Integration (Summation for discrete plies)
            A[0, 0] += Q11_b * dz
            A[0, 1] += Q12_b * dz
            A[0, 2] += Q16_b * dz
            A[1, 1] += Q22_b * dz
            A[1, 2] += Q26_b * dz
            A[2, 2] += Q66_b * dz

            # YENİ: Stress recovery için Q_bar sakla
            Q_bar = np.array([
                [Q11_b, Q12_b, Q16_b],
                [Q12_b, Q22_b, Q26_b],
                [Q16_b, Q26_b, Q66_b]
            ])
            self.Q_bar_list.append((angle, Q_bar))

        # Symmetry
        A[1, 0] = A[0, 1]
        A[2, 0] = A[0, 2]
        A[2, 1] = A[1, 2]

        return A

    def transform_to_material_axes(self, sigma_global_vec, angle_deg):
        """
        Global gerilmeleri malzeme (fiber) eksenine dönüştürür.

        Dönüşüm Matrisi (Filament eksen dönüşümü):
        ┌ sigma_1  ┐   ┌  c^2    s^2    2cs  ┐ ┌ sigma_x ┐
        │ sigma_2  │ = │  s^2    c^2   -2cs  │ │ sigma_y │
        └ tau_12   ┘   └ -cs    cs   c^2-s^2 ┘ └ tau_xy  ┘

        Neden gerekli?
        -------------
        Hasar kriterlerini (Tsai-Wu, Tsai-Hill, Max Stress) uygulamak için
        gerilmelerin fiber yönünde (1-2 ekseni) ifade edilmesi şarttır.
        Vasiliev, Advanced Mechanics, Bölüm 2.3 - Stress Transformation
        """
        rad = math.radians(angle_deg)
        c = np.cos(rad)
        s = np.sin(rad)

        T = np.array([
            [c ** 2,  s ** 2,  2 * c * s],
            [s ** 2,  c ** 2, -2 * c * s],
            [-c * s,  c * s,   c ** 2 - s ** 2]
        ])
        return T @ sigma_global_vec  # [sigma_1, sigma_2, tau_12]


# =============================================================================
# MODULE 1b: STRESS RECOVERY ENGINE
# =============================================================================
class StressRecovery:
    """
    Segment bazlı gerilme geri-kazanımı - CLT tabanlı tam strain recovery.

    Yöntem:
    -------
    İnce cidar kabulü: N_s = 0  (teğet membran kuvveti sıfır)
    Ama eps_s != 0  - Poisson ve anizotropi katkısından teğet strain var.

    Akış:
      1. N_x (bending), N_xs (shear flow) hesaplanır  [N/m]
      2. N_s = 0 kabulüyle A matrisi denkleminden eps_x, eps_s, gam_xs cozulur
         [N_x ]   [B11 B12 B14] [eps_x ]
         [N_s ] = [B12 B22 B24] [eps_s ]   ->  N_s=0 -> eps_s CLT'den cikar
         [N_xs]   [B14 B24 B44] [gam_xs]
      3. Her ply icin Q_bar_k * eps_vektoru -> [sigma_x, sigma_s, tau_xs]_k
      4. T(theta_k) donusumu -> [sigma_1, sigma_2, tau_12]_k
      5. Kritik ply: |sigma_1| maksimum olan ply secilir

    Bu yaklasimda sigma_s elle sifir konmaz - CLT'den dogal olarak cikar.
    Boylece 0 derece ply'da sigma_2 != 0, 90 derece ply'da sigma_1 != 0 dogru cikar.
    """

    def __init__(self, material_solver, layup_angles):
        self.mat     = material_solver
        self.layup   = layup_angles
        self.t_total = len(layup_angles) * material_solver.t_ply

        # B matrisini hesapla ve tersini sakla - strain recovery icin (Vasiliev: B = Kollar: A)
        B = material_solver.compute_membrane_stiffness(layup_angles)
        try:
            self.B_inv = np.linalg.inv(B)
        except np.linalg.LinAlgError:
            self.B_inv = np.zeros((3, 3))

    def recover_segment_stresses(self, segment, N_axial=0.0):
        """
        Tek bir segment uzerinde CLT tabanli tam stress recovery.

        Koordinat sistemi: (x, s, n)
          x  : eksenel / span yonu
          s  : kontur tegeti
          n  : duvara dik (kalinlik yonu - ihmal)

        Adimlar:
        --------
        ADIM 1: Membran kuvvetleri
            N_x  = N_axial        (bending'den)
            N_s  = 0              (ince cidar kabulu)
            N_xs = shear_flow     (Bredt-Batho'dan)

        ADIM 2: CLT strain recovery
            [eps_x, eps_s, gam_xs] = B_inv * [N_x, N_s, N_xs]
            eps_s Poisson + anizotropi etkisiyle dogal cikar.

        ADIM 3: Ply gerilmeleri
            sigma_xs_k = Q_bar_k * eps_vec

        ADIM 4: Malzeme ekseni donusumu
            [sigma_1, sigma_2, tau_12]_k = T(theta_k) * sigma_xs_k

        ADIM 5: Kritik ply secimi - |sigma_1| maksimum
        """
        # --- ADIM 1: Membran kuvvetleri ---
        N_vec = np.array([N_axial, 0.0, segment.shear_flow])

        # --- ADIM 2: CLT strain recovery ---
        eps_vec = self.B_inv @ N_vec   # [eps_x, eps_s, gam_xs]

        # --- ADIM 3 & 4: Her ply icin gerilme ve malzeme ekseni donusumu ---
        ply_results = []
        for (angle_deg, Q_bar) in self.mat.Q_bar_list:
            sigma_xs = Q_bar @ eps_vec   # [sigma_x, sigma_s, tau_xs]
            s_mat    = self.mat.transform_to_material_axes(sigma_xs, angle_deg)
            ply_results.append({
                'angle':   angle_deg,
                'sigma_x': sigma_xs[0],
                'sigma_s': sigma_xs[1],
                'tau_xs':  sigma_xs[2],
                'sigma_1': s_mat[0],
                'sigma_2': s_mat[1],
                'tau_12':  s_mat[2],
            })

        # --- ADIM 5: Kritik ply ---
        if ply_results:
            crit = max(ply_results, key=lambda p: abs(p['sigma_1']))
            segment.sigma_x      = crit['sigma_x']
            segment.sigma_s      = crit['sigma_s']
            segment.tau_xy       = crit['tau_xs']
            segment.sigma_1      = crit['sigma_1']
            segment.sigma_2      = crit['sigma_2']
            segment.tau_12       = crit['tau_12']
            segment.critical_ply = crit['angle']
        else:
            segment.sigma_x = segment.sigma_s = segment.tau_xy = 0.0
            segment.sigma_1 = segment.sigma_2 = segment.tau_12 = 0.0
            segment.critical_ply = 0.0

        segment.ply_stress_results = ply_results

        return {
            'sigma_x':      segment.sigma_x,
            'sigma_y':      segment.sigma_s,
            'tau_xy':       segment.tau_xy,
            'sigma_1':      segment.sigma_1,
            'sigma_2':      segment.sigma_2,
            'tau_12':       segment.tau_12,
            'critical_ply': segment.critical_ply,
        }

    def recover_all_segments(self, segments, wing_section=None, My=0.0, Mx=0.0):
        """Tum segmentler icin stress recovery yapar."""
        results = []
        for seg in segments:
            N_ax = 0.0
            if wing_section is not None and (My != 0.0 or Mx != 0.0):
                xm   = (seg.node1.x + seg.node2.x) / 2 - wing_section.xc
                ym   = (seg.node1.y + seg.node2.y) / 2 - wing_section.yc
                A    = seg.material
                Bz_s = A[0,0] - (A[0,1]**2 / A[1,1]) if A[1,1] > 0 else A[0,0]
                if wing_section.D_x0 > 0:
                    N_ax = Bz_s * (My * ym / wing_section.D_x0)
            res = self.recover_segment_stresses(seg, N_axial=N_ax)
            res['segment_id'] = seg.id
            res['type']       = seg.type
            results.append(res)
        return results

    def print_summary(self, results):
        """Stress recovery sonuclarini tablo olarak yazdirir."""
        print("\n" + "=" * 90)
        print(f"{'SEG':>4} {'TIP':>6} | "
              f"{'s_x [MPa]':>10} {'s_s [MPa]':>10} {'t_xs [MPa]':>10} | "
              f"{'s_1 [MPa]':>10} {'s_2 [MPa]':>10} {'t_12 [MPa]':>10}")
        print("-" * 90)
        for r in results:
            print(f"{r['segment_id']:>4} {r['type']:>6} | "
                  f"{r['sigma_x']/1e6:>10.3f} {r['sigma_y']/1e6:>10.3f} "
                  f"{r['tau_xy']/1e6:>10.3f} | "
                  f"{r['sigma_1']/1e6:>10.3f} {r['sigma_2']/1e6:>10.3f} "
                  f"{r['tau_12']/1e6:>10.3f}")
        print("=" * 90)


# =============================================================================
# MODULE 2: CROSS-SECTIONAL ANALYSIS (VAM)
# =============================================================================
class WingSection:
    def __init__(self, airfoil_code="2412", chord=1.0, n_points=200):
        self.chord = chord
        self.n_points = n_points
        self.code = airfoil_code
        self._generate_mesh()

        # Material Property Distribution
        self.B_matrix_dist = np.zeros((len(self.s_loc), 3, 3))

        # Variational Coefficients
        self.an_dist = np.zeros_like(self.s_loc)
        self.bn_dist = np.zeros_like(self.s_loc)
        self.Bn_dist = np.zeros_like(self.s_loc)
        self.Bz_dist = np.zeros_like(self.s_loc)

        # Warping Functions (Vasiliev Theory)
        self.Phi_torsion_dist = np.zeros_like(self.s_loc)  # Geometric Torsion
        self.Phi_x_dist = np.zeros_like(self.s_loc)  # Shear Warping (x)
        self.Phi_y_dist = np.zeros_like(self.s_loc)  # Shear Warping (y)

        # Loads and Normals
        self.Pressure_Surface = np.zeros_like(self.s_loc)
        self.Normal_Vectors = np.zeros((len(self.s_loc), 2))

    def _generate_mesh(self):
        """Generates NACA 4-digit airfoil coordinates."""
        theta = np.linspace(0, np.pi, self.n_points)
        x = 0.5 * (1 - np.cos(theta))

        m = int(self.code[0]) / 100
        p = int(self.code[1]) / 10
        t = int(self.code[2:]) / 100

        yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1015 * x ** 4)
        yc = np.zeros_like(x)

        mask1 = x <= p
        mask2 = x > p

        if p > 0:
            yc[mask1] = m / p ** 2 * (2 * p * x[mask1] - x[mask1] ** 2)
            yc[mask2] = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x[mask2] - x[mask2] ** 2)

        xu = x * self.chord
        yu = (yc + yt) * self.chord
        xl = (x * self.chord)[::-1]
        yl = (yc - yt)[::-1] * self.chord

        # Trailing edge kapatma: NACA formulundeki yt(x=1)!=0 hatasini duzelt
        yl[0] = 0.0; yu[-1] = 0.0
        self.x_raw = np.concatenate([xl, xu[1:]])
        self.y_raw = np.concatenate([yl, yu[1:]])

        dx = np.diff(self.x_raw)
        dy = np.diff(self.y_raw)
        self.s_loc = np.concatenate([[0], np.cumsum(np.sqrt(dx ** 2 + dy ** 2))])
        self.max_thickness = (np.max(self.y_raw) - np.min(self.y_raw))

        # Enclosed Area (Green's Theorem)
        self.Area_enclosed = 0.5 * np.abs(np.dot(self.x_raw, np.roll(self.y_raw, 1)) -
                                          np.dot(self.y_raw, np.roll(self.x_raw, 1)))

    def discretize_with_spars(self, spar_locations_percent, spar_thickness, spar_material, skin_material,
                              refinements=20):
        """
        GÜNCELLENMİŞ VERSİYON V3 (FIXED INTERPOLATION):
        Veriyi Y eksenine göre ayırıp sıralayarak interpolasyon hatasını (Merdiven şekli) çözer.
        """
        self.nodes = []
        self.segments = []
        self.cells = []

        # 1. Sınırları Belirle
        spar_x_coords = [loc * self.chord for loc in spar_locations_percent]
        boundaries = [0.0] + spar_x_coords + [self.chord]
        boundaries.sort()

        node_counter = 0
        seg_counter = 0
        prev_right_spar = None

        # --- KRİTİK DÜZELTME: VERİ AYIKLAMA VE SIRALAMA ---
        X = self.x_raw
        Y = self.y_raw

        mask_up = Y >= -1e-6
        x_up_src = X[mask_up]
        y_up_src = Y[mask_up]

        mask_lo = Y < 1e-6
        x_low_src = X[mask_lo]
        y_low_src = Y[mask_lo]

        idx_up = np.argsort(x_up_src)
        x_up_src = x_up_src[idx_up]
        y_up_src = y_up_src[idx_up]

        idx_lo = np.argsort(x_low_src)
        x_low_src = x_low_src[idx_lo]
        y_low_src = y_low_src[idx_lo]

        # --- ANA DÖNGÜ (Her Hücre İçin) ---
        for i in range(len(boundaries) - 1):
            x_start = boundaries[i]
            x_end = boundaries[i + 1]
            cell_segments = []

            # --- A) ALT KABUK (BOTTOM SKIN) ---
            x_steps = np.linspace(x_start, x_end, refinements + 1)

            y_curr = np.interp(x_steps[0], x_low_src, y_low_src)
            current_node = Node(node_counter, x_steps[0], y_curr)
            node_counter += 1
            self.nodes.append(current_node)
            node_bottom_left = current_node

            for k in range(refinements):
                x_next = x_steps[k + 1]
                y_next = np.interp(x_next, x_low_src, y_low_src)

                next_node = Node(node_counter, x_next, y_next)
                node_counter += 1
                self.nodes.append(next_node)

                s_skin = Segment(seg_counter, current_node, next_node, self.max_thickness / 50, skin_material, "skin")
                cell_segments.append(s_skin); self.segments.append(s_skin); seg_counter += 1

                current_node = next_node

            node_bottom_right = current_node

            # --- B) SAĞ DUVAR (RIGHT SPAR) veya KUYRUK KENARI ---
            if x_end >= self.chord * 0.999:
                # Kuyruk kenarı: alt skin son node'unu üst skin başlangıcı olarak paylaş
                # Böylece trailing edge de kapalı kontur - ayrı node yaratılmaz
                node_top_right = node_bottom_right
                s_right = None
            else:
                y_u_end = np.interp(x_end, x_up_src, y_up_src)
                node_top_right = Node(node_counter, x_end, y_u_end)
                node_counter += 1
                self.nodes.append(node_top_right)
                s_right = Segment(seg_counter, node_bottom_right, node_top_right, spar_thickness, spar_material, "spar")
                cell_segments.append(s_right); self.segments.append(s_right); seg_counter += 1

            # --- C) ÜST KABUK (TOP SKIN) ---
            x_steps_rev = np.linspace(x_end, x_start, refinements + 1)
            curr_node_top = node_top_right

            for k in range(refinements):
                x_next = x_steps_rev[k + 1]
                y_next = np.interp(x_next, x_up_src, y_up_src)

                # Hücum kenarında (x_start=0, son adım): yeni node yaratma,
                # alt skinin ilk node'unu (node_bottom_left) doğrudan kullan.
                # Böylece kontur fiziksel olarak kapalı - tek node, tek nokta.
                if k == refinements - 1 and x_start <= 0.001:
                    next_node = node_bottom_left  # Node paylaşımı - kontur kapandı
                else:
                    next_node = Node(node_counter, x_next, y_next)
                    node_counter += 1
                    self.nodes.append(next_node)

                s_skin = Segment(seg_counter, curr_node_top, next_node, self.max_thickness / 50, skin_material, "skin")
                cell_segments.append(s_skin); self.segments.append(s_skin); seg_counter += 1

                curr_node_top = next_node

            node_top_left = curr_node_top

            # --- D) SOL DUVAR (LEFT SPAR) veya HÜCUM KENARI ---
            if x_start > 0.001:
                # Normal sol spar
                if prev_right_spar is not None:
                    s_left = prev_right_spar
                    cell_segments.append(s_left)
                else:
                    s_left = Segment(seg_counter, node_top_left, node_bottom_left, spar_thickness, spar_material, "spar")
                    cell_segments.append(s_left); self.segments.append(s_left); seg_counter += 1
            # x_start = 0: node_top_left zaten node_bottom_left - kontur zaten kapalı, segment gerekmez

            prev_right_spar = s_right
            new_cell = Cell(i, cell_segments)
            self.cells.append(new_cell)

        return self.cells

    def assign_stiffness_matrix(self, B_mat_3x3):
        """Assigns the computed A-matrix to the entire cross-section."""
        for i in range(len(self.s_loc)):
            self.B_matrix_dist[i] = B_mat_3x3

    def recompute_from_segments(self):
        """
        Spar eklendikten sonra kesit özelliklerini segment bazlı günceller.
        compute_sectional_properties ham NACA konturunda çalıştığından,
        spar katkılarını görmek için bu metodun ayrıca çağrılması gerekiyor.
        """
        if not self.segments:
            return

        # Ağırlıklı merkez (centroid) — Vasiliev: xc = ∫Bz*·x ds / ∫Bz* ds
        EA = 0.0; EA_x = 0.0; EA_y = 0.0
        for seg in self.segments:
            A   = seg.material
            B22 = A[1, 1]
            Bz  = A[0, 0] - A[0, 1]**2 / B22 if B22 > 1e-12 else A[0, 0]
            ds  = seg.length
            xm  = (seg.node1.x + seg.node2.x) / 2.0
            ym  = (seg.node1.y + seg.node2.y) / 2.0
            EA   += Bz * ds
            EA_x += Bz * xm * ds
            EA_y += Bz * ym * ds

        if EA < 1e-12:
            return

        self.B_stiff = EA
        self.xc      = EA_x / EA
        self.yc      = EA_y / EA

        # Eğilme rijitlikleri — Steiner + lokal atalet
        D_x0 = 0.0; D_y0 = 0.0; D_xy0 = 0.0
        for seg in self.segments:
            A   = seg.material
            B22 = A[1, 1]
            Bz  = A[0, 0] - A[0, 1]**2 / B22 if B22 > 1e-12 else A[0, 0]
            ds  = seg.length
            dx  = seg.node2.x - seg.node1.x
            dy  = seg.node2.y - seg.node1.y
            xm  = (seg.node1.x + seg.node2.x) / 2.0 - self.xc
            ym  = (seg.node1.y + seg.node2.y) / 2.0 - self.yc
            D_x0  += Bz * ym**2 * ds + Bz * ds * dy**2 / 12.0
            D_y0  += Bz * xm**2 * ds + Bz * ds * dx**2 / 12.0
            D_xy0 += Bz * xm * ym * ds

        self.D_x0  = D_x0
        self.D_y0  = D_y0
        self.D_xy0 = D_xy0
        nx = D_xy0 / D_x0 if D_x0 > 1e-12 else 0.0
        ny = D_xy0 / D_y0 if D_y0 > 1e-12 else 0.0
        denom = 1.0 - nx * ny
        self.k = 1.0 / denom if abs(denom) > 1e-9 else 1.0

        # Dış skin konturunu warp/Sx/Sy hesabı için güncelle
        outer = [s for s in self.segments if s.type == "skin"]
        x_list, y_list, B_list = [], [], []
        for seg in outer:
            x_list.append(seg.node1.x); y_list.append(seg.node1.y)
            B_list.append(seg.material.copy())
        if outer:
            x_list.append(outer[-1].node2.x); y_list.append(outer[-1].node2.y)
            B_list.append(outer[-1].material.copy())

        x_arr = np.array(x_list); y_arr = np.array(y_list)
        dx_c  = np.diff(x_arr);   dy_c  = np.diff(y_arr)
        s_arr = np.concatenate([[0.0], np.cumsum(np.sqrt(dx_c**2 + dy_c**2))])
        B_mat = np.zeros((len(x_arr), 3, 3))
        for i, Bm in enumerate(B_list): B_mat[i] = Bm

        self.x_raw         = x_arr
        self.y_raw         = y_arr
        self.s_loc         = s_arr
        self.B_matrix_dist = B_mat

        if self.cells:
            self.Area_enclosed = sum(c.area for c in self.cells)
        else:
            self.Area_enclosed = 0.5 * abs(
                np.dot(x_arr, np.roll(y_arr, 1)) - np.dot(y_arr, np.roll(x_arr, 1)))

        # Warping fonksiyonlarını güncelle, sonra scalar değerleri yeniden yaz
        self.compute_sectional_properties()
        self.B_stiff = EA
        self.xc = EA_x / EA;  self.yc = EA_y / EA
        self.D_x0 = D_x0;     self.D_y0 = D_y0;  self.D_xy0 = D_xy0
        self.k = 1.0 / denom if abs(denom) > 1e-9 else 1.0
        self.x_bar = self.x_raw - self.xc
        self.y_bar = self.y_raw - self.yc

        B11_ = self.B_matrix_dist[:, 0, 0]
        B12_ = self.B_matrix_dist[:, 0, 1]
        B22_ = self.B_matrix_dist[:, 1, 1]
        Bz_d = np.where(B22_ > 1e-12, B11_ - B12_**2 / B22_, B11_)
        self.Bz_dist = Bz_d
        self.Sx_dist = cumulative_trapezoid(Bz_d * self.y_bar, self.s_loc, initial=0)
        self.Sy_dist = cumulative_trapezoid(Bz_d * self.x_bar, self.s_loc, initial=0)
        self.S_dist  = cumulative_trapezoid(Bz_d,              self.s_loc, initial=0)

        print(f"Kesit güncellendi — xc={self.xc:.4f} m, yc={self.yc:.4f} m, "
              f"D_x0={self.D_x0:.3e} N·m², EA={self.B_stiff:.3e} N")

    def compute_sectional_properties(self):
        """
        Computes effective beam stiffnesses and warping functions based on
        anisotropic beam theory.
        """
        # Extract Matrix Components
        B11 = self.B_matrix_dist[:, 0, 0]
        B12 = self.B_matrix_dist[:, 0, 1]
        B22 = self.B_matrix_dist[:, 1, 1]
        B14 = self.B_matrix_dist[:, 0, 2]
        B24 = self.B_matrix_dist[:, 1, 2]
        B44 = self.B_matrix_dist[:, 2, 2]

        # Reduced Stiffness Coefficients (Vasiliev B-terms)
        self.Bz_dist = B11 - (B12 ** 2) / B22
        Bzs = B14 - (B12 * B24) / B22
        Bs = B44 - (B24 ** 2) / B22

        # Coupling Coefficients
        self.an_dist = self.Bz_dist / Bs
        self.bn_dist = Bzs / Bs
        self.Bn_dist = self.Bz_dist - (Bzs ** 2) / Bs

        # Geometric Integration (Stiffness & Centroid)
        EA = robust_integration(self.Bz_dist, self.s_loc)
        self.B_stiff = EA
        self.xc = robust_integration(self.Bz_dist * self.x_raw, self.s_loc) / EA
        self.yc = robust_integration(self.Bz_dist * self.y_raw, self.s_loc) / EA
        self.x_bar, self.y_bar = self.x_raw - self.xc, self.y_raw - self.yc

        # Moments of Inertia
        self.D_x0 = robust_integration(self.Bz_dist * self.y_bar ** 2, self.s_loc)
        self.D_y0 = robust_integration(self.Bz_dist * self.x_bar ** 2, self.s_loc)
        self.D_xy0 = robust_integration(self.Bz_dist * self.x_bar * self.y_bar, self.s_loc)

        # Principal Axis Correction Factor (k)
        nx = self.D_xy0 / self.D_x0 if self.D_x0 != 0 else 0
        ny = self.D_xy0 / self.D_y0 if self.D_y0 != 0 else 0
        denom = 1.0 - nx * ny
        self.k = 1.0 / denom if abs(denom) > 1e-9 else 1.0

        # Static Moments (Sectorial Coordinates)
        self.Sy_dist = cumulative_trapezoid(self.Bz_dist * self.x_bar, self.s_loc, initial=0)
        self.Sx_dist = cumulative_trapezoid(self.Bz_dist * self.y_bar, self.s_loc, initial=0)
        self.S_dist  = cumulative_trapezoid(self.Bz_dist, self.s_loc, initial=0)

        # --- WARPING FUNCTION CALCULATION ---
        bn, Bn = self.bn_dist, self.Bn_dist
        Fx, Fy = self.Sy_dist, self.Sx_dist
        S, k = self.B_stiff, self.k
        Dx, Dy = self.D_x0, self.D_y0
        xb, yb = self.x_bar, self.y_bar

        # 1. Shear Warping X (Phi_x)
        int_bnFx   = robust_integration(bn * Fx, self.s_loc)
        int_bnFx_y = robust_integration(bn * Fx * yb, self.s_loc)
        int_bnFx_x = robust_integration(bn * Fx * xb, self.s_loc)

        self.Phi_x_dist = (bn * Fx) - \
                          (Bn / S) * int_bnFx - \
                          (Bn * k * yb / Dx) * int_bnFx_y - \
                          (Bn * k * xb / Dy) * int_bnFx_x

        # 2. Shear Warping Y (Phi_y)
        int_bnFy   = robust_integration(bn * Fy, self.s_loc)
        int_bnFy_y = robust_integration(bn * Fy * yb, self.s_loc)
        int_bnFy_x = robust_integration(bn * Fy * xb, self.s_loc)

        self.Phi_y_dist = (bn * Fy) - \
                          (Bn / S) * int_bnFy - \
                          (Bn * k * yb / Dx) * int_bnFy_y - \
                          (Bn * k * xb / Dy) * int_bnFy_x

        # 3. Torsional Warping Phi(s) — Vasiliev Eq. 10.112
        # Phi(s) = b_n - (Bn/S)*int(b_n ds)
        #              - (Bn*k*ybar/Dx)*int(b_n*ybar ds)
        #              - (Bn*k*xbar/Dy)*int(b_n*xbar ds)
        # Note: y0=yc, x0=xc (centroid), so (y-y0)=yb, (x-x0)=xb
        int_bn   = robust_integration(bn, self.s_loc)
        int_bn_y = robust_integration(bn * yb, self.s_loc)
        int_bn_x = robust_integration(bn * xb, self.s_loc)

        self.Phi_torsion_dist = bn \
            - (Bn / S) * int_bn \
            - (Bn * k * yb / Dx) * int_bn_y \
            - (Bn * k * xb / Dy) * int_bn_x

        # Effective Shear Stiffness approximation
        self.GA_eff = robust_integration(self.Bn_dist, self.s_loc) * 0.5

    def get_exact_compliance_matrix(self):
        """
        Constructs the full 6x6 Compliance Matrix (C) for the beam section.
        All 21 independent terms per Vasiliev & Morozov Eq. (10.118).

        Index convention (0-based):
          0 -> bending x (M_x)
          1 -> bending y (M_y)
          2 -> tension   (N)
          3 -> shear x   (Q_x)
          4 -> shear y   (Q_y)
          5 -> torsion   (T)
        """
        C = np.zeros((6, 6))

        S   = self.B_stiff          # EA = integral(Bz* ds)
        Dx  = self.D_x0             # integral(Bz* y_bar^2 ds)
        Dy  = self.D_y0             # integral(Bz* x_bar^2 ds)
        Dxy = self.D_xy0            # integral(Bz* x_bar y_bar ds)
        k   = self.k                # 1 / (1 - nx*ny)
        xc  = self.xc
        yc  = self.yc
        x0  = xc                    # Vasiliev notation: x0, y0 = centroid coords
        y0  = yc
        A   = self.Area_enclosed

        an  = self.an_dist          # Bz* / Bs  (scalar field on contour)
        bn  = self.bn_dist          # Bzs / Bs
        Bn  = self.Bn_dist          # Bz* - Bzs^2/Bs

        xb  = self.x_bar            # x - xc
        yb  = self.y_bar            # y - yc

        # KASKATI DÜZELTME: Vasiliev Eq. 10.54 Normalizasyonu
        # (Statik momentleri eğilme rijitliklerine bölüp k ile çarpıyoruz)
        Fx = -(k / Dy) * self.Sy_dist if Dy > 0 else np.zeros_like(self.Sy_dist)
        Fy = -(k / Dx) * self.Sx_dist if Dx > 0 else np.zeros_like(self.Sx_dist)       # running integral: Bz* y_bar

        Phi_x = self.Phi_x_dist
        Phi_y = self.Phi_y_dist
        Phi   = self.Phi_torsion_dist   # torsional warping (Phi_T)

        nx = Dxy / Dx if Dx > 0 else 0.0
        ny = Dxy / Dy if Dy > 0 else 0.0

        def I(f): return robust_integration(f, self.s_loc)

        # ----------------------------------------------------------------
        # Row/Col 0-1: Bending (M_x, M_y)  — Vasiliev c11, c22, c12
        # ----------------------------------------------------------------
        C[0, 0] = k / Dx if Dx > 0 else 0.0
        C[1, 1] = k / Dy if Dy > 0 else 0.0
        C[0, 1] = C[1, 0] = -k * ny / Dy if Dy > 0 else 0.0   # = -k*nx/Dx

        # ----------------------------------------------------------------
        # Row/Col 0-1 x Row/Col 2: Bending-Tension coupling  c13, c23
        # c13 = k/Dx * y0 + k*nx/Dy * x0
        # c23 = k/Dy * x0 + k*ny/Dx * y0
        # ----------------------------------------------------------------
        C[0, 2] = C[2, 0] = (k / Dx) * y0 + (k * nx / Dy) * x0 if Dx > 0 and Dy > 0 else 0.0
        C[1, 2] = C[2, 1] = (k / Dy) * x0 + (k * ny / Dx) * y0 if Dx > 0 and Dy > 0 else 0.0

        # ----------------------------------------------------------------
        # Row/Col 0-1 x Row/Col 3-4: Bending-Shear coupling  c14,c15,c24,c25
        # c14 = -k/Dx * integral(bn Fx y_bar ds)
        # c15 = -k/Dx * integral(bn Fy y_bar ds)
        # c24 = -k/Dy * integral(bn Fx x_bar ds)
        # c25 = -k/Dy * integral(bn Fy x_bar ds)
        # ----------------------------------------------------------------
        I_bnFx_y = I(bn * Fx * yb)
        I_bnFy_y = I(bn * Fy * yb)
        I_bnFx_x = I(bn * Fx * xb)
        I_bnFy_x = I(bn * Fy * xb)

        C[0, 3] = C[3, 0] = -(k / Dx) * I_bnFx_y if Dx > 0 else 0.0
        C[0, 4] = C[4, 0] = -(k / Dx) * I_bnFy_y if Dx > 0 else 0.0
        C[1, 3] = C[3, 1] = -(k / Dy) * I_bnFx_x if Dy > 0 else 0.0
        C[1, 4] = C[4, 1] = -(k / Dy) * I_bnFy_x if Dy > 0 else 0.0

        # ----------------------------------------------------------------
        # Row/Col 0-1 x Row/Col 5: Bending-Torsion coupling  c16, c26
        # c16 = -k/(2*A*Dx) * integral(bn y_bar ds)
        # c26 = -k/(2*A*Dy) * integral(bn x_bar ds)
        # ----------------------------------------------------------------
        I_bn_y = I(bn * yb)
        I_bn_x = I(bn * xb)

        C[0, 5] = C[5, 0] = -(k / (2 * A * Dx)) * I_bn_y if A > 0 and Dx > 0 else 0.0
        C[1, 5] = C[5, 1] = -(k / (2 * A * Dy)) * I_bn_x if A > 0 and Dy > 0 else 0.0

        # ----------------------------------------------------------------
        # Row/Col 2: Tension  c33
        # c33 = 1/S + k/Dx*(y0^2 - nx*x0*y0) + k/Dy*(x0^2 - ny*x0*y0)
        # ----------------------------------------------------------------
        C[2, 2] = (1.0 / S if S > 0 else 0.0) + \
                  ((k / Dx) * (y0**2 - nx * x0 * y0) if Dx > 0 else 0.0) + \
                  ((k / Dy) * (x0**2 - ny * x0 * y0) if Dy > 0 else 0.0)

        # ----------------------------------------------------------------
        # Row/Col 2 x Row/Col 3-4: Tension-Shear coupling  c34, c35
        # c34 = -1/S * integral(bn Fx ds) + ky0/Dx * integral(bn Fx y_bar ds)
        #                                  + kx0/Dy * integral(bn Fx x_bar ds)
        # c35 = -1/S * integral(bn Fy ds) + kx0/Dy * integral(bn Fy x_bar ds)
        #                                  + ky0/Dx * integral(bn Fy y_bar ds)
        # ----------------------------------------------------------------
        I_bnFx = I(bn * Fx)
        I_bnFy = I(bn * Fy)

        C[2, 3] = C[3, 2] = (-(1.0 / S) * I_bnFx if S > 0 else 0.0) + \
                             ((k * y0 / Dx) * I_bnFx_y if Dx > 0 else 0.0) + \
                             ((k * x0 / Dy) * I_bnFx_x if Dy > 0 else 0.0)

        C[2, 4] = C[4, 2] = (-(1.0 / S) * I_bnFy if S > 0 else 0.0) + \
                             ((k * x0 / Dy) * I_bnFy_x if Dy > 0 else 0.0) + \
                             ((k * y0 / Dx) * I_bnFy_y if Dx > 0 else 0.0)

        # ----------------------------------------------------------------
        # Row/Col 2 x Row/Col 5: Tension-Torsion coupling  c36
        # c36 = -1/(2*A*S) * integral(bn ds)
        # ----------------------------------------------------------------
        I_bn = I(bn)
        C[2, 5] = C[5, 2] = -(1.0 / (2 * A * S)) * I_bn if A > 0 and S > 0 else 0.0

        # ----------------------------------------------------------------
        # Row/Col 3-5: Shear + Torsion terms — NUMERICAL PERTURBATION
        #
        # Vasiliev Eq. 10.118 formulas for c44,c55,c45,c46,c56,c66
        # assume a single-cell enclosed area A.  For a multicell section
        # the torsional flow couples across cells, so those formulas give
        # wrong values (factor ~2 error on c66, orders-of-magnitude on c56).
        #
        # Instead: apply unit loads one at a time, run the full multicell
        # system (calculate_open_flows_advanced + solve_multicell_system),
        # and read off the twist rate.  For a linear system this is exact.
        #   C[i, j] = response_i  when load_j = 1, all others = 0
        #
        # Shear flexibility (c44, c55, c45): curvature response not directly
        # available from the current solver, so we use the analytical
        # single-cell formula — these are dominated by open-section geometry
        # and the multicell correction is negligible for shear.
        # ----------------------------------------------------------------

        # Analytic shear terms (single-cell error negligible here)
        C[3, 3] = I((Phi_x**2 - 2*bn*Fx*Phi_x + an*Fx**2) / Bn)
        C[4, 4] = I((Phi_y**2 - 2*bn*Fy*Phi_y + an*Fy**2) / Bn)
        C[3, 4] = C[4, 3] = I((Phi_x*Phi_y - bn*Fx*Phi_y - bn*Phi_x*Fy + an*Fx*Fy) / Bn)

        # Numerical: torsion row/col (3 terms: c46, c56, c66)
        # Save current shear flow state, restore after each probe
        saved_flows = [seg.shear_flow for seg in self.segments]

        def _probe_twist(Qx, Qy, T):
            """Apply unit load, solve multicell, return twist, restore state."""
            self.calculate_open_flows_advanced(Q_y=Qy, Q_x=Qx)
            _, th = self.solve_multicell_system(T_torque_applied=T)
            # restore
            for seg, sf in zip(self.segments, saved_flows):
                seg.shear_flow = sf
            return th if th is not None else 0.0

        c46 = _probe_twist(Qx=1.0, Qy=0.0, T=0.0)   # Θ' per unit Q_x
        c56 = _probe_twist(Qx=0.0, Qy=1.0, T=0.0)   # Θ' per unit Q_y
        c66 = _probe_twist(Qx=0.0, Qy=0.0, T=1.0)   # Θ' per unit T

        C[3, 5] = C[5, 3] = c46
        C[4, 5] = C[5, 4] = c56
        C[5, 5] = c66
        # _probe_twist ve diğer işlemler bittikten sonra, 'return C' satırından hemen önce:
        print("\n--- RASYONEL KESİT RİJİTLİKLERİ ---")
        print(f"S  (Eksenel Rijitlik EA)  : {S:.5e}")
        print(f"Dx (Eğilme Rijitliği EIx) : {Dx:.5e}")
        print(f"Dy (Eğilme Rijitliği EIy) : {Dy:.5e}")
        print("-----------------------------------")

        print("\n--- TAM UYGUNLUK MATRİSİ [C] ---")
        with np.printoptions(precision=4, suppress=True):
            print(C)
        print("-----------------------------------\n")
        return C

    def generate_load_distribution(self, total_lift_target_Nm,
                                    P_z_uniform=0.0,
                                    centrifugal_load=0.0,
                                    omega_rpm=0.0, radius_m=1.0, rho_kg_m3=1600.0):
        """
        Generates surface load distributions for the cross-section.

        Two independent load channels (Vasiliev §10.4.10):

        Channel 1 — P_n (normal wall pressure) [N/m²]:
            Synthetic NACA aerofoil-like distribution, scaled to produce
            total_lift_target_Nm lift per unit span.  Contributes to f_y
            and m_z (torsion) only.  N_P = 0 for this channel.

        Channel 2 — P_z (axial/spanwise surface load) [N/m²]:
            Two sub-options (can be combined):
            a) P_z_uniform : constant spanwise pressure [N/m²] — represents
               a uniform body force in the x-direction (e.g. simplified
               centrifugal approximation).
            b) centrifugal_load flag:  uses omega_rpm, radius_m, rho_kg_m3
               to compute P_z = rho * t * omega^2 * r  [N/m²] uniform over
               all wall segments (thin-shell centrifugal body force).
               This is the helicopter blade scenario of Vasiliev §10.4.10.

        Stores
        ------
        self.Pressure_Surface  : P_n array at contour nodes [N/m²]
        self.Pz_Surface        : P_z array at contour nodes [N/m²]
        self.Normal_Vectors    : unit outward normal at each contour node
        """
        x_norm = (self.x_raw - np.min(self.x_raw)) / self.chord
        mid_idx = len(x_norm) // 2

        # ── Channel 1: P_n (normal aerodynamic pressure) ─────────────────────
        raw_pressure = np.zeros_like(x_norm)
        raw_pressure[:mid_idx] = 0.3 * (1.0 - x_norm[:mid_idx]) ** 2
        xc_upper = x_norm[mid_idx:]
        raw_pressure[mid_idx:] = -2.5 * np.sqrt(xc_upper + 0.01) * (1.0 - xc_upper)

        dx = np.gradient(self.x_raw)
        dy = np.gradient(self.y_raw)
        ds = np.sqrt(dx**2 + dy**2)
        nx = -dy / (ds + 1e-12)
        ny =  dx / (ds + 1e-12)
        self.Normal_Vectors[:, 0] = nx
        self.Normal_Vectors[:, 1] = ny

        lift_raw = np.sum(-raw_pressure * ny * ds)
        scale = total_lift_target_Nm / lift_raw if abs(lift_raw) > 1e-9 else 0.0
        self.Pressure_Surface = raw_pressure * scale   # P_n [N/m²]

        # ── Channel 2: P_z (axial/spanwise body force) ───────────────────────
        Pz = np.zeros_like(x_norm)

        if P_z_uniform != 0.0:
            # Uniform spanwise surface load on all walls
            Pz += P_z_uniform

        if centrifugal_load and omega_rpm > 0.0:
            # Centrifugal body force: P_z = rho * t_wall * omega^2 * r  [N/m²]
            # t_wall: use average ply thickness * n_plies as representative wall thickness
            # This is the helicopter blade scenario (Vasiliev §10.4.10, Fig. 10.47)
            omega_rad = omega_rpm * 2.0 * np.pi / 60.0
            t_wall = getattr(self, 't_total', 0.0024)   # fallback 16 plies * 0.15mm
            Pz_centrifugal = rho_kg_m3 * t_wall * omega_rad**2 * radius_m
            Pz += Pz_centrifugal
            print(f"  Centrifugal P_z = {Pz_centrifugal:.2f} N/m²  "
                  f"(omega={omega_rad:.2f} rad/s, r={radius_m} m, rho={rho_kg_m3} kg/m³)")

        self.Pz_Surface = Pz
        return self.Pressure_Surface, self.Pz_Surface

    def get_segment_loads(self):
        """
        Interpolates P_n and P_z from contour nodes to segment midpoints.

        Returns
        -------
        P_n_seg : P_n [N/m²] at each segment midpoint (normal pressure)
        P_z_seg : P_z [N/m²] at each segment midpoint (axial body force)
                  → used directly as P_z_dist in calculate_open_flows_advanced()

        Interpolation method: nearest-neighbour on normalised arc-length.
        """
        from scipy.interpolate import interp1d

        # Build normalised arc-length at contour nodes
        dx      = np.gradient(self.x_raw)
        dy      = np.gradient(self.y_raw)
        ds_raw  = np.sqrt(dx**2 + dy**2)
        s_raw   = np.concatenate([[0], np.cumsum(ds_raw[:-1])])
        s_norm  = s_raw / (s_raw[-1] + 1e-12)

        # Segment midpoint arc-length (nearest node on raw contour)
        s_mids = []
        for seg in self.segments:
            xm = (seg.node1.x + seg.node2.x) / 2.0
            ym = (seg.node1.y + seg.node2.y) / 2.0
            idx = int(np.argmin((self.x_raw - xm)**2 + (self.y_raw - ym)**2))
            s_mids.append(s_norm[idx])
        s_mids = np.array(s_mids)

        def _interp(field):
            if field is None or np.all(field == 0):
                return np.zeros(len(self.segments))
            f = interp1d(s_norm, field, bounds_error=False, fill_value=0.0)
            return f(s_mids)

        Pn_seg = _interp(getattr(self, 'Pressure_Surface', None))
        Pz_seg = _interp(getattr(self, 'Pz_Surface', None))
        return Pn_seg, Pz_seg

    def get_resultant_loads_from_pressure(self):
        """
        Integrates surface pressure to get resultant distributed beam loads
        per Vasiliev Eq. 10.137.

        Coordinate convention (Fig. 10.47):
          P_n : pressure normal to wall (positive outward)
          P_s : pressure tangent to contour (assumed 0 for aero pressure)
          P_z : axial (spanwise) pressure component (0 for aero pressure)

          P_x =  P_s cos β + P_n sin β   (x-component)
          P_y =  P_n cos β − P_s sin β   (y-component)

        Resultant loads (Eq. 10.137):
          f_x = ∫ P_x ds       f_y = ∫ P_y ds       f_z = ∫ P_z ds
          m_x = ∫ P_z · y_e ds             (moment from axial load)
          m_y = ∫ P_z · x_e ds
          m_z = ∫ (P_x · y_e − P_y · x_e) ds   (torque from transverse load)

        For PURE AERODYNAMIC NORMAL PRESSURE (P_s = 0, P_z = 0):
          • f_z = 0, m_x = 0, m_y = 0  →  N_P = 0  (no axial surface flow)
          • f_y ≠ 0  →  contributes to Q_y (already in N_Q)
          • m_z ≠ 0  →  contributes to T_z (torsion from aero pressure)

        N_P is only nonzero when P_z ≠ 0, e.g. centrifugal loads on
        helicopter blades or spanwise body forces (Vasiliev §10.4.10).

        Returns
        -------
        f_z, m_x, m_y : for N_P via calculate_open_flows_advanced()
        f_y            : transverse resultant → add to Q_y
        m_z            : torsional resultant  → add to T_torque
        """
        if not hasattr(self, 'Pressure_Surface') or self.Pressure_Surface is None:
            return 0.0, 0.0, 0.0, 0.0, 0.0

        dx  = np.gradient(self.x_raw)
        dy  = np.gradient(self.y_raw)
        ds_arr = np.sqrt(dx**2 + dy**2)

        # Unit tangent and outward normal vectors
        tx =  dx / (ds_arr + 1e-12)
        ty =  dy / (ds_arr + 1e-12)
        nx = -ty          # outward normal: rotate tangent +90°
        ny =  tx

        P   = self.Pressure_Surface    # P_n [N/m²], P_s = 0 assumed
        x_e = self.x_raw - self.xc
        y_e = self.y_raw - self.yc

        # Transverse components from P_n (P_s = 0 → P_x = P_n*nx, P_y = P_n*ny)
        P_x = P * nx
        P_y = P * ny

        f_x = float(np.trapz(P_x, dx=ds_arr))
        f_y = float(np.trapz(P_y, dx=ds_arr))
        m_z = float(np.trapz(P_x * y_e - P_y * x_e, dx=ds_arr))

        # Axial loads: zero for aerodynamic pressure
        f_z = 0.0
        m_x = 0.0
        m_y = 0.0

        return f_z, m_x, m_y, f_y, m_z

    def compute_shear_flow(self, Q_y, q_y, Q_x=0, q_x=0, f_z=0, T_z=0):
        """Calculates shear flow distribution in the cross section."""
        if self.D_x0 == 0:
            return np.zeros_like(self.s_loc), np.zeros_like(self.s_loc), np.zeros_like(self.s_loc)

        # 1. Shear Force Contribution
        term_Qy = (Q_y / self.D_x0) * self.Sx_dist
        term_Qx = (Q_x / self.D_y0) * self.Sy_dist
        N_Q = - self.k * (term_Qy + term_Qx)

        # 2. Moment Flux Contribution
        # Vasiliev: Yayılı yük (q) ve eksenel kuvvet (f_z) katkısı
        # Bu terim kanat yüzeyine gelen aerodinamik yükten gelen N_P akısıdır.
        term_axial = (f_z / self.B_stiff) * self.S_dist
        integral_Pz = f_z * self.s_loc
        term_mx = q_y * (self.Sx_dist / self.D_x0)
        term_my = q_x * (self.Sy_dist / self.D_y0)
        N_P = term_axial - integral_Pz + self.k * (term_mx + term_my)

        # 3. Closing Flux (Bredt)
        N_open = N_Q + N_P
        dx_seg = np.diff(self.x_bar)
        dy_seg = np.diff(self.y_bar)
        sector_areas = 0.5 * (self.x_bar[:-1] * dy_seg - self.y_bar[:-1] * dx_seg)
        N_avg = 0.5 * (N_open[:-1] + N_open[1:])
        moment_integral = np.sum(N_avg * 2 * sector_areas)
        N0 = (1.0 / (2 * self.Area_enclosed)) * (T_z - moment_integral)

        return N_Q + N_P + N0, N_Q, N_P


    def calculate_open_flows_advanced(self, Q_y, Q_x=0,
                                       f_z=0.0, m_x=0.0, m_y=0.0,
                                       P_z_dist=None):
        """
        Vasiliev Eq. 10.110 + 10.139 (beams with surface/body forces).

        Shear flow = N_Q + N_P  (open section, cut at leading edge)

        N_Q  — shear force contribution (Eq. 10.110):
            N_Q = -(Q_y/D_x0)*S_x(s) - (Q_x/D_y0)*S_y(s)

        N_P  — distributed surface/body load contribution (Eq. 10.139):
            N_P = (f_z/B)*S_bar(s)
                  - INT_0^s P_z dn                          [axial load integral]
                  + k * [ S_x_bar(s)/D_x * (m_x - y0*f_z)
                        + S_y_bar(s)/D_y * (m_y - x0*f_z) ]

        Parameters
        ----------
        Q_y, Q_x    : transverse shear forces [N]
        f_z         : distributed axial (spanwise) force per unit length [N/m]
        m_x, m_y    : distributed moments per unit length [N·m/m]
        P_z_dist    : array of axial surface load intensity at each segment
                      midpoint [N/m²] — if None, N_P = 0
        """
        for seg in self.segments:
            seg.shear_flow = 0.0
        if self.D_x0 == 0:
            return

        S_bar  = 0.0   # running INT(Bz ds)              for tension term
        Sx     = 0.0   # running INT(Bz * y_bar ds)      for N_Q bending-x
        Sy     = 0.0   # running INT(Bz * x_bar ds)      for N_Q bending-y
        int_Pz = 0.0   # running INT(P_z dn)             for N_P axial load

        B      = self.B_stiff   # EA = INT(Bz ds)  — total tensile stiffness
        k      = self.k
        D_x    = self.D_x0
        D_y    = self.D_y0
        x0     = self.xc
        y0     = self.yc

        use_NP = (P_z_dist is not None) or (f_z != 0.0) or (m_x != 0.0) or (m_y != 0.0)

        for idx, seg in enumerate(self.segments):
            A    = seg.material
            B22  = A[1, 1]
            Bz   = A[0,0] - A[0,1]**2 / B22 if B22 > 1e-12 else A[0,0]
            ds   = seg.length
            ym   = (seg.node1.y + seg.node2.y) / 2.0 - y0
            xm   = (seg.node1.x + seg.node2.x) / 2.0 - x0

            dSbar = Bz * ds
            dSx   = Bz * ym * ds
            dSy   = Bz * xm * ds

            # Segment midpoint running values (trapezoid)
            S_bar_mid = S_bar + dSbar / 2.0
            Sx_mid    = Sx    + dSx   / 2.0
            Sy_mid    = Sy    + dSy   / 2.0

            # ── N_Q (Vasiliev Eq. 10.110) ─────────────────────────────────
            NQ = 0.0
            if D_x > 0:
                NQ -= (k * Q_y / D_x) * Sx_mid
            if D_y > 0 and Q_x != 0:
                NQ -= (k * Q_x / D_y) * Sy_mid

            # ── N_P (Vasiliev Eq. 10.139) ─────────────────────────────────
            NP = 0.0
            if use_NP:
                # Surface axial load at this segment
                Pz_mid = P_z_dist[idx] if P_z_dist is not None else 0.0
                int_Pz_mid = int_Pz + Pz_mid * ds / 2.0  # trapezoid midpoint

                # Term 1: (f_z / B) * S_bar(s)
                t1 = (f_z / B) * S_bar_mid if B > 0 else 0.0

                # Term 2: -INT_0^s P_z dn
                t2 = -int_Pz_mid

                # Term 3: k * [Sx_bar/D_x*(m_x - y0*f_z) + Sy_bar/D_y*(m_y - x0*f_z)]
                t3 = 0.0
                if D_x > 0:
                    t3 += (Sx_mid / D_x) * (m_x - y0 * f_z)
                if D_y > 0:
                    t3 += (Sy_mid / D_y) * (m_y - x0 * f_z)
                t3 *= k

                NP = t1 + t2 + t3

                # accumulate P_z integral
                int_Pz += Pz_mid * ds

            seg.shear_flow = NQ + NP

            # accumulate running integrals
            S_bar += dSbar
            Sx    += dSx
            Sy    += dSy

    def solve_multicell_system(self, T_torque_applied):
        """
        Vasiliev Eq. 10.167 sistemi.
        Bilinmeyenler: [N0_1, N0_2, ..., N0_n, Theta_prime]
        Denklem i:
          1/(2*A_i) * [ int(N_Q*omega_i/B44 ds)
                       + sum_j(N0_j * int(omega_i*omega_j/B44 ds)) ] = Theta_prime
        Moment denklemi (Eq. 10.166):
          int(N_Q rds) + 2*sum_i(N0_i*A_i) = T_z
        """
        n = len(self.cells)
        if n == 0:
            return None, None

        # B44 = B44 - B24^2/B22 (shear stiffness, Vasiliev)
        def B44(seg):
            A = seg.material
            B22 = A[1,1]
            return A[2,2] - A[1,2]**2 / B22 if B22 > 1e-12 else A[2,2]

        # omega_i(seg): +1 eger seg cell_i icinde, -1 eger ortak duvar diger hucre
        # ilk gordugu hucre sahip (+1), digeri (-1)
        owner = {}
        for i, cell in enumerate(self.cells):
            for seg in cell.segments:
                if id(seg) not in owner:
                    owner[id(seg)] = i

        def omega(seg, i):
            o = owner[id(seg)]
            if o == i:
                return +1.0
            # seg baska hucrenin de konturunda mi?
            for seg2 in self.cells[i].segments:
                if seg2 is seg:
                    return -1.0
            return 0.0

        # K matrisi ve RHS (n+1 x n+1)
        K = np.zeros((n + 1, n + 1))
        R = np.zeros(n + 1)

        for i in range(n):
            Ai = self.cells[i].area
            # int(N_Q * omega_i / B44 ds)  -> RHS[i]
            intNQ = 0.0
            for seg in self.cells[i].segments:
                w = omega(seg, i)
                intNQ += seg.shear_flow * w * seg.length / B44(seg)
            R[i] = -intNQ / (2 * Ai)
            K[i, n] = -1.0       # -Theta_prime
            K[n, i] =  2 * Ai   # moment denklemi

            # int(omega_i * omega_j / B44 ds)
            for j in range(n):
                val = 0.0
                for seg in self.cells[i].segments:
                    wi = omega(seg, i)
                    wj = omega(seg, j)
                    if wi != 0 and wj != 0:
                        val += wi * wj * seg.length / B44(seg)
                K[i, j] += val / (2 * Ai)

        # Moment denklemi RHS: T_z - int(N_Q * r ds)
        # Düz segment için: int(r ds) = x1*y2 - x2*y1
        intNQ_moment = 0.0
        for seg in self.segments:
            x1, y1 = seg.node1.x - self.xc, seg.node1.y - self.yc
            x2, y2 = seg.node2.x - self.xc, seg.node2.y - self.yc
            intNQ_moment += seg.shear_flow * (x1 * y2 - x2 * y1)
        R[n] = T_torque_applied - intNQ_moment

        try:
            sol = np.linalg.solve(K, R)
        except np.linalg.LinAlgError:
            print("HATA: Matris tekil!")
            return None, None

        N0_vals    = sol[:n]
        twist_rate = sol[n]

        # N_zs = N_Q + sum_i(N0_i * omega_i)   Eq. 10.164
        for seg in self.segments:
            for i in range(n):
                w = omega(seg, i)
                if w != 0:
                    seg.shear_flow += N0_vals[i] * w

        return N0_vals, twist_rate

    def _find_common_segment(self, cell1, cell2):
        for s1 in cell1.segments:
            for s2 in cell2.segments:
                if s1 is s2:
                    return s1
        return None

    def _distribute_results_to_segments(self, N_values):
        pass  # solve_multicell_system icerisinde yapiliyor artik


# =============================================================================
# MODULE 3: GLOBAL WING ANALYZER (MAKRO - MİKRO ENTEGRASYON OMURGASI)
# =============================================================================
from scipy.integrate import cumulative_trapezoid
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.widgets import Slider
from matplotlib.gridspec import GridSpec


class GlobalWingAnalyzer:
    def __init__(self, root_section, L, taper_ratio=1.0, num_stations=100):
        self.root_sec = root_section
        self.L = L
        self.taper_ratio = taper_ratio
        self.num_stations = num_stations
        self.z = np.linspace(0, L, num_stations)

        self.C_matrices = []
        print("[Solver] Esneklik matrisi [C] hesaplanıyor...")
        C_root = self.root_sec.get_exact_compliance_matrix()
        for _ in self.z:
            self.C_matrices.append(C_root)

        self.Vy = np.zeros(num_stations)
        self.Mx = np.zeros(num_stations)
        self.Tz = np.zeros(num_stations)

    def apply_aerodynamic_load(self, qy_func, tz_func=None):
        print("[Solver] Aerodinamik yayılı yükler iç yüklere (V, M) dönüştürülüyor...")
        qy = qy_func(self.z)

        Vy_temp = cumulative_trapezoid(qy, self.z, initial=0)
        self.Vy = Vy_temp[-1] - Vy_temp

        Mx_temp = cumulative_trapezoid(self.Vy, self.z, initial=0)
        self.Mx = Mx_temp[-1] - Mx_temp

        if tz_func:
            tz = tz_func(self.z)
            Tz_temp = cumulative_trapezoid(tz, self.z, initial=0)
            self.Tz = Tz_temp[-1] - Tz_temp

    def apply_tip_point_load(self, Py, Tz=0.0):
        """
        Kanadın en ucuna (Z=L) uygulanan tekil yükleri (Point Load) iç yüklere dönüştürür.
        Statik denge gereği kesme sabit, moment lineerdir.
        """
        print(f"[Solver] Uca tekil yük uygulanıyor: Py = {Py} N, Tz = {Tz} Nm")

        # Kesme Kuvveti (Vy): Kiriş boyunca sabit
        self.Vy = np.full(self.num_stations, Py)

        # Eğilme Momenti (Mx): Uçta 0, kökte Py * L
        self.Mx = Py * (self.L - self.z)

        # Burulma Momenti (Tz): Kiriş boyunca sabit
        self.Tz = np.full(self.num_stations, Tz)
    def calculate_displacements(self):
        print("[Solver] Kaskatı 3D kinematik deplasmanlar hesaplanıyor...")
        kappa_x = np.zeros(self.num_stations)
        gamma_y = np.zeros(self.num_stations)
        kappa_z = np.zeros(self.num_stations)

        for i in range(self.num_stations):
            C = self.C_matrices[i]
            kappa_x[i] = C[0, 0] * self.Mx[i] + C[0, 4] * self.Vy[i] + C[0, 5] * self.Tz[i]
            gamma_y[i] = C[4, 0] * self.Mx[i] + C[4, 4] * self.Vy[i] + C[4, 5] * self.Tz[i]
            kappa_z[i] = C[5, 0] * self.Mx[i] + C[5, 4] * self.Vy[i] + C[5, 5] * self.Tz[i]

        theta_x = cumulative_trapezoid(kappa_x, self.z, initial=0)
        v_bend = cumulative_trapezoid(theta_x, self.z, initial=0)
        v_shear = cumulative_trapezoid(gamma_y, self.z, initial=0)

        self.v = v_bend + v_shear
        self.phi = cumulative_trapezoid(kappa_z, self.z, initial=0)
        self.u = np.zeros(self.num_stations)

    def get_root_internal_loads(self):
        return {"Vy_root": self.Vy[0], "Mx_root": self.Mx[0], "Tz_root": self.Tz[0]}

    def plot_macro_results(self):
        fig, axs = plt.subplots(3, 1, figsize=(10, 12))
        fig.patch.set_facecolor('#0d1220')

        for ax in axs:
            ax.set_facecolor('#1e293b')
            ax.tick_params(colors='white')
            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')
            ax.spines['bottom'].set_color('gray')
            ax.spines['top'].set_color('none')
            ax.spines['right'].set_color('none')
            ax.spines['left'].set_color('gray')
            ax.grid(True, color='#334155', linestyle='--', alpha=0.7)

        axs[0].plot(self.z, self.v * 1000, color='#ef4444', linewidth=2.5)
        axs[0].set_title('Dikey Çökme (Vertical Deflection - v) vs Z Ekseni', color='white', fontweight='bold')
        axs[0].set_ylabel('Deplasman [mm]')

        axs[1].plot(self.z, self.Vy, color='#3b82f6', linewidth=2.5)
        axs[1].set_title('Kesme Kuvveti Dağılımı (Vy) vs Z Ekseni', color='white', fontweight='bold')
        axs[1].set_ylabel('Kuvvet [N]')

        axs[2].plot(self.z, np.degrees(self.phi), color='#10b981', linewidth=2.5)
        axs[2].set_title('Burulma Açısı (Twist Angle - $\\phi$) vs Z Ekseni', color='white', fontweight='bold')
        axs[2].set_ylabel('Açı [Derece]')
        axs[2].set_xlabel('Kiriş Uzunluğu Z [m]', fontweight='bold')

        plt.tight_layout()
        print(
            "\n[BİLGİ] Makro grafikler açıldı. Lütfen inceledikten sonra pencereyi kapatın. Kapatınca Stress Recovery (GUI) başlayacak.")
        plt.show(block=True)


# =============================================================================
# MAIN EXECUTION (İnfaz Bloğu)
# =============================================================================
if __name__ == "__main__":
    print("=== KOMPOZİT KANAT ANALİZİ BAŞLATILIYOR ===")

    # 1. Malzeme Tanımla
    comp_solver = CompositeMaterialSolver(E1=181e9, E2=10.3e9, G12=7.17e9, v12=0.28, ply_thickness=0.00015)
    stacking_sequence = [45, -45, 0, 90] * 8
    skin_mat = comp_solver.compute_membrane_stiffness(stacking_sequence)
    spar_mat = comp_solver.compute_membrane_stiffness([45, -45] * 4)

    # 2. Kanat Kesitini Oluştur (NACA 2412)
    sec = WingSection(chord=2.0, n_points=200)
    sec.assign_stiffness_matrix(skin_mat)
    sec.compute_sectional_properties()
    print(f"Bending Stiffness (Dx0): {sec.D_x0:.2e}")

    # 3. Multicell Yapıyı Kur
    print("\n--- Multicell Yapı Kuruluyor ---")
    sec.discretize_with_spars(spar_locations_percent=[0.20, 0.60], spar_thickness=0.0012, spar_material=spar_mat,
                              skin_material=skin_mat)
    sec.recompute_from_segments()

    # 4. MAKRO ANALİZ: Yayılı Yük Entegrasyonu
    wing_span = 5.0
    analyzer = GlobalWingAnalyzer(root_section=sec, L=wing_span, taper_ratio=1.0)
#         YÜKLERİN TANIMLANMASI            #
################################################################### onemliiiiii
################################################# oneemliiii
###################################################################################### onemliiiii
#önemli yük tanımları
#    def qy_aerodynamic(z):
#        return np.full_like(z, 2000.0)  # 2000 N/m yayılı yük


#    analyzer.apply_aerodynamic_load(qy_func=qy_aerodynamic)
    # Uçtan 1000 N aşağı doğru (Py) yük veriyoruz.
    analyzer.apply_tip_point_load(Py=1000.0, Tz=0.0)
######################################################################### onemliiiii
################################################################################################## onemliiiiiiiiiii
############################################################################# onemliiiiiiiiiiiiiiiiiii
    analyzer.calculate_displacements()

    # Hangi kesit için shear flow / stress recovery yapılacak?
    # 0.0 = kök (max yük), L = uç; istediğin değeri buraya yaz.
    z_analysis = 0.0
    idx_z    = int(np.argmin(np.abs(analyzer.z - z_analysis)))
    Q_shear  = analyzer.Vy[idx_z]
    My_bend  = analyzer.Mx[idx_z]
    T_torque = analyzer.Tz[idx_z]

    # Önce Makro Grafikleri Çizdir
    analyzer.plot_macro_results()

    # 5. MİKRO ANALİZ (Stress Recovery & Shear Flow)
    print(f"\n--- Z = {analyzer.z[idx_z]:.2f} m KESİTİ İÇ YÜKLERİ ---")
    print(f"Kesme Kuvveti  (Vy): {Q_shear:.2f} N")
    print(f"Eğilme Momenti (Mx): {My_bend:.2f} Nm")
    print(f"Burulma Momenti(Tz): {T_torque:.2f} Nm")

    sec.calculate_open_flows_advanced(Q_y=Q_shear)
    flows, twist = sec.solve_multicell_system(T_torque_applied=T_torque)

    print("\n--- SONUÇLAR ---")
    print(f"Hücre Sirkülasyonları (N0): {flows}")
    print(f"Birim Dönme Açısı (Twist) : {twist:.6f} rad/m")

    skin_solver = CompositeMaterialSolver(E1=140e9, E2=10e9, G12=5e9, v12=0.3, ply_thickness=0.00015)
    skin_solver.compute_membrane_stiffness(stacking_sequence)
    spar_solver = CompositeMaterialSolver(E1=140e9, E2=10e9, G12=5e9, v12=0.3, ply_thickness=0.00015)
    spar_solver.compute_membrane_stiffness([45, -45] * 4)

    skin_stress_engine = StressRecovery(skin_solver, stacking_sequence)
    spar_stress_engine = StressRecovery(spar_solver, [45, -45] * 4)

    stress_results = []
    for seg in sec.segments:
        engine = spar_stress_engine if seg.type == "spar" else skin_stress_engine
        xm = (seg.node1.x + seg.node2.x) / 2 - sec.xc
        ym = (seg.node1.y + seg.node2.y) / 2 - sec.yc
        A = seg.material
        B11 = A[0, 0];
        B12 = A[0, 1];
        B22 = A[1, 1]
        Bz_s = B11 - (B12 ** 2 / B22) if B22 > 0 else B11
        N_ax = Bz_s * (My_bend * ym / sec.D_x0) if sec.D_x0 > 0 else 0.0

        res = engine.recover_segment_stresses(seg, N_axial=N_ax)
        res['segment_id'] = seg.id
        res['type'] = seg.type
        stress_results.append(res)

    skin_stress_engine.print_summary(stress_results)

    # 6. İNTERAKTİF GÖRSELLEŞTİRME (SENİN ARAYÜZÜN)
    cmap = plt.cm.jet

    all_ply_sigma1, all_ply_sigma2, all_ply_tau12 = [], [], []
    sigma_x_all = np.array([s.sigma_x / 1e6 for s in sec.segments])
    sigma_s_all = np.array([s.sigma_s / 1e6 for s in sec.segments])
    tau_xs_all = np.array([s.tau_xy / 1e6 for s in sec.segments])

    n_ply = len(skin_solver.Q_bar_list)

    for ply_idx in range(n_ply):
        s1_list, s2_list, t12_list = [], [], []
        for seg in sec.segments:
            pr_list = seg.ply_stress_results
            pr = pr_list[ply_idx] if ply_idx < len(pr_list) else pr_list[-1]
            s1_list.append(pr["sigma_1"] / 1e6)
            s2_list.append(pr["sigma_2"] / 1e6)
            t12_list.append(pr["tau_12"] / 1e6)
        all_ply_sigma1.append(np.array(s1_list))
        all_ply_sigma2.append(np.array(s2_list))
        all_ply_tau12.append(np.array(t12_list))

    all_ply_sigma1 = np.array(all_ply_sigma1)
    all_ply_sigma2 = np.array(all_ply_sigma2)
    all_ply_tau12 = np.array(all_ply_tau12)
    seg_x = np.array([[s.node1.x, s.node2.x] for s in sec.segments])
    seg_y = np.array([[s.node1.y, s.node2.y] for s in sec.segments])

    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor('#0f111a')
    gs = GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.45, left=0.06, right=0.96, top=0.92, bottom=0.18)

    ax_sx, ax_s1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_sy, ax_s2 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    ax_txy, ax_t12 = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])


    def style_ax(ax):
        ax.set_facecolor('#080b10')
        ax.tick_params(colors='#555', labelsize=8)
        ax.xaxis.label.set_color('#666')
        ax.yaxis.label.set_color('#666')
        for spine in ax.spines.values(): spine.set_edgecolor('#222')


    def init_axis(ax, values, title, unit, fixed=True):
        style_ax(ax)
        vmin_, vmax_ = np.min(values), np.max(values)
        if abs(vmax_ - vmin_) < 1e-10: vmin_, vmax_ = -0.01, 0.01
        norm_ = plt.Normalize(vmin=vmin_, vmax=vmax_)
        lines = [
            ax.plot(seg_x[i], seg_y[i], '-', linewidth=3.5, color=cmap(norm_(values[i])), solid_capstyle='round')[0] for
            i in range(len(sec.segments))]
        sm_ = plt.cm.ScalarMappable(cmap=cmap, norm=norm_)
        sm_.set_array([])
        cb = plt.colorbar(sm_, ax=ax, pad=0.02, fraction=0.046)
        cb.set_label(unit, color='#888', fontsize=9)
        cb.ax.yaxis.set_tick_params(color='#555')
        plt.setp(cb.ax.yaxis.get_ticklabels(), color='#888', fontsize=8)
        ax.set_title(title, fontsize=10, color='#ccc', pad=6)
        ax.set_xlabel("Chord [m]", fontsize=8, color='#666')
        ax.set_ylabel("Thickness [m]", fontsize=8, color='#666')
        ax.set_aspect('equal')
        ax.grid(True, linestyle='--', alpha=0.15, color='#444')
        return lines, sm_, cb


    def update_lines(lines, sm_, cb, values):
        vmin_, vmax_ = np.min(values), np.max(values)
        if abs(vmax_ - vmin_) < 1e-10: vmin_, vmax_ = -0.01, 0.01
        norm_ = plt.Normalize(vmin=vmin_, vmax=vmax_)
        sm_.set_norm(norm_)
        cb.update_normal(sm_)
        for i, ln in enumerate(lines): ln.set_color(cmap(norm_(values[i])))


    lines_sx, sm_sx, cb_sx = init_axis(ax_sx, sigma_x_all, "σ_x  [Global Axial]", "MPa", True)
    lines_sy, sm_sy, cb_sy = init_axis(ax_sy, sigma_s_all, "σ_s  [Teğet Normal]", "MPa", True)
    lines_txy, sm_txy, cb_txy = init_axis(ax_txy, tau_xs_all, "τ_xs  [Wall Shear]", "MPa", True)
    lines_s1, sm_s1, cb_s1 = init_axis(ax_s1, all_ply_sigma1[0], "σ₁  [Fiber Dir.] - Ply 1", "MPa", False)
    lines_s2, sm_s2, cb_s2 = init_axis(ax_s2, all_ply_sigma2[0], "σ₂  [Matrix Dir.] - Ply 1", "MPa", False)
    lines_t12, sm_t12, cb_t12 = init_axis(ax_t12, all_ply_tau12[0], "τ₁₂  [In-Plane Shear] - Ply 1", "MPa", False)

    suptitle_obj = fig.suptitle(
        f"NACA 2412 Multicell Composite - Ply-Level Stress Recovery\nPly 1/{n_ply}  |  My={My_bend:.0f} N·m  |  Q={Q_shear:.0f} N  |  T={T_torque:.0f} N·m",
        fontsize=11, color='#ddd', y=0.98)


    def update_plots(ply_i):
        angle_deg = skin_solver.Q_bar_list[ply_i][0]
        update_lines(lines_s1, sm_s1, cb_s1, all_ply_sigma1[ply_i])
        update_lines(lines_s2, sm_s2, cb_s2, all_ply_sigma2[ply_i])
        update_lines(lines_t12, sm_t12, cb_t12, all_ply_tau12[ply_i])
        ax_s1.set_title(f"σ₁  [Fiber Dir.]  -  Ply {ply_i + 1}  ({angle_deg:+.0f}°)", fontsize=10, color='#ccc', pad=6)
        ax_s2.set_title(f"σ₂  [Matrix Dir.]  -  Ply {ply_i + 1}  ({angle_deg:+.0f}°)", fontsize=10, color='#ccc', pad=6)
        ax_t12.set_title(f"τ₁₂  [In-Plane Shear]  -  Ply {ply_i + 1}  ({angle_deg:+.0f}°)", fontsize=10, color='#ccc',
                         pad=6)
        suptitle_obj.set_text(
            f"NACA 2412 Multicell Composite - Ply-Level Stress Recovery\nPly {ply_i + 1}/{n_ply}  |  My={My_bend:.0f} N·m  |  Q={Q_shear:.0f} N  |  T={T_torque:.0f} N·m")
        fig.canvas.draw_idle()


    ax_slider = fig.add_axes([0.15, 0.07, 0.70, 0.035])
    ax_slider.set_facecolor('#0d1220')
    slider = Slider(ax=ax_slider, label='PLY', valmin=1, valmax=n_ply, valinit=1, valstep=1, color='#3b82f6')
    slider.label.set_color('#aaa')
    slider.valtext.set_color('#3b82f6')
    slider.valtext.set_fontsize(13)
    slider.valtext.set_fontweight('bold')


    def on_slider_change(val):
        ply_i = int(slider.val) - 1
        update_plots(ply_i)


    slider.on_changed(on_slider_change)


    def on_key(event):
        if event.key == 'right':
            slider.set_val(min(slider.val + 1, n_ply))
        elif event.key == 'left':
            slider.set_val(max(slider.val - 1, 1))


    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()
    print("\nInteraktif pencere kapatıldı.")