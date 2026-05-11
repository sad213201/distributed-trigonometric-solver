import numpy as np
from concurrent.futures import ProcessPoolExecutor
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import threading
import time
import json
import csv
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib
matplotlib.use('TkAgg')

# =============================================================================
# 1. МАТЕМАТИЧЕСКАЯ МОДЕЛЬ
# =============================================================================
class TrigonometricSystem:
    """
    Система тригонометрических уравнений:
    sin(x_i) + cos(x_{i+1 mod n}) = c_i, где i = 0..n-1
    """
    def __init__(self, n, constants):
        self.n = int(n)
        self.constants = np.array(constants, dtype=float)

    def get_equations_text(self):
        """Возвращает текстовое представление системы уравнений"""
        lines = []
        for i in range(self.n):
            j = (i + 1) % self.n
            lines.append(f"sin(x[{i}]) + cos(x[{j}]) = {self.constants[i]:.6f}")
        return "\n".join(lines)

    def evaluate(self, x):
        """Вычисляет вектор невязок F(x)"""
        x_next = np.roll(x, -1)
        return np.sin(x) + np.cos(x_next) - self.constants

    def jacobian(self, x):
        """Вычисляет матрицу Якоби J(x) = dF/dx"""
        n = self.n
        J = np.zeros((n, n))
        np.fill_diagonal(J, np.cos(x))
        next_idx = (np.arange(n) + 1) % n
        J[np.arange(n), next_idx] = -np.sin(x[next_idx])
        return J

# =============================================================================
# 2. АЛГОРИТМ НЬЮТОНА С ОТСЛЕЖИВАНИЕМ СХОДИМОСТИ
# =============================================================================
class NewtonSolver:
    @staticmethod
    def solve(system, x0, tol=1e-8, max_iter=100):
        """
        Решает систему методом Ньютона
        Возвращает результат и историю сходимости
        """
        x = x0.copy()
        history = {'iterations': [], 'residuals': [], 'steps': []}
        
        for k in range(max_iter):
            F = system.evaluate(x)
            norm_F = np.linalg.norm(F)
            
            history['iterations'].append(k)
            history['residuals'].append(norm_F)
            
            if norm_F < tol:
                return {
                    "solution": x, 
                    "iterations": k, 
                    "converged": True, 
                    "residual": norm_F,
                    "history": history
                }
            
            J = system.jacobian(x)
            try:
                delta = np.linalg.solve(J, F)
                history['steps'].append(np.linalg.norm(delta))
            except np.linalg.LinAlgError:
                return {
                    "solution": x, 
                    "iterations": k, 
                    "converged": False, 
                    "error": "Матрица Якоби вырождена",
                    "history": history
                }
            
            x -= delta
            
            if np.linalg.norm(delta) < tol:
                return {
                    "solution": x, 
                    "iterations": k + 1, 
                    "converged": True, 
                    "residual": norm_F,
                    "history": history
                }
        
        return {
            "solution": x, 
            "iterations": max_iter, 
            "converged": False, 
            "error": "Превышено максимальное число итераций",
            "residual": norm_F,
            "history": history
        }

def _worker_solve(args):
    """Функция для выполнения в отдельном процессе"""
    n, constants, x0, tol, max_iter, system_id = args
    system = TrigonometricSystem(n, constants)
    result = NewtonSolver.solve(system, x0, tol, max_iter)
    result['system_id'] = system_id
    return result

# =============================================================================
# 3. РАСПРЕДЕЛЁННЫЙ ИСПОЛНИТЕЛЬ
# =============================================================================
class DistributedSolver:
    def __init__(self, workers=4):
        self.workers = workers

    def solve_multiple(self, tasks, progress_callback=None):
        """Решает множество систем с отслеживанием прогресса"""
        results = []
        total = len(tasks)
        completed = 0
        
        with ProcessPoolExecutor(max_workers=self.workers) as executor:
            for result in executor.map(_worker_solve, tasks):
                results.append(result)
                completed += 1
                if progress_callback:
                    progress_callback(completed, total)
        
        return results

# =============================================================================
# 4. ГРАФИЧЕСКИЙ ИНТЕРФЕЙС
# =============================================================================
class SolverApp:
    def __init__(self):
        # Создаем главное окно
        self.root = tk.Tk()
        self.root.title("Распределенная система решения тригонометрических уравнений (метод Ньютона)")
        self.root.geometry("1400x900")
        
        # Настраиваем стили
        self._setup_styles()
        
        # Создаем распределенный решатель
        self.distributed = DistributedSolver(workers=4)
        self.results_data = []
        
        # Строим интерфейс
        self._build_ui()
        
        # Показываем начальную систему
        self._show_initial_system()

    def _setup_styles(self):
        """Настраивает стили для виджетов"""
        style = ttk.Style()
        style.configure('Title.TLabel', font=('Helvetica', 14, 'bold'))
        style.configure('Header.TLabel', font=('Helvetica', 11, 'bold'))
        style.configure('Result.TLabel', font=('Consolas', 9))
        style.configure('Success.TLabel', foreground='green', font=('Helvetica', 10, 'bold'))
        style.configure('Error.TLabel', foreground='red', font=('Helvetica', 10, 'bold'))

    def _build_ui(self):
        """Создает пользовательский интерфейс"""
        # ===== ВЕРХНЯЯ ПАНЕЛЬ С ИНФОРМАЦИЕЙ =====
        info_frame = ttk.LabelFrame(self.root, text="Информация о системе", padding=10)
        info_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(info_frame, text="Метод решения: Ньютона для систем нелинейных уравнений", 
                 style='Title.TLabel').pack(anchor=tk.W)
        ttk.Label(info_frame, text="Тип уравнений: Тригонометрические (sin + cos)", 
                 style='Result.TLabel').pack(anchor=tk.W)
        ttk.Label(info_frame, text="Распределенные вычисления: ProcessPoolExecutor (многопроцессорность)", 
                 style='Result.TLabel').pack(anchor=tk.W)

        # ===== СРЕДНЯЯ ЧАСТЬ С ДВУМЯ ПАНЕЛЯМИ =====
        middle_frame = ttk.Frame(self.root)
        middle_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # ЛЕВАЯ ПАНЕЛЬ - Система уравнений и параметры
        left_panel = ttk.Frame(middle_frame)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 5))
        
        # Система уравнений
        sys_frame = ttk.LabelFrame(left_panel, text="Система уравнений", padding=5)
        sys_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.sys_text = scrolledtext.ScrolledText(sys_frame, height=10, width=50, 
                                                   font=("Consolas", 10), state=tk.DISABLED,
                                                   bg='#f0f0f0')
        self.sys_text.pack(fill=tk.BOTH, expand=True)
        
        # Параметры
        param_frame = ttk.LabelFrame(left_panel, text="Параметры вычислений", padding=10)
        param_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(param_frame, text="Размерность системы:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.ent_dim = ttk.Entry(param_frame, width=10)
        self.ent_dim.insert(0, "8")
        self.ent_dim.grid(row=0, column=1, padx=5, pady=2)
        
        ttk.Label(param_frame, text="Количество систем:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.ent_num = ttk.Entry(param_frame, width=10)
        self.ent_num.insert(0, "6")
        self.ent_num.grid(row=1, column=1, padx=5, pady=2)
        
        ttk.Label(param_frame, text="Точность (tol):").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.ent_tol = ttk.Entry(param_frame, width=10)
        self.ent_tol.insert(0, "1e-8")
        self.ent_tol.grid(row=2, column=1, padx=5, pady=2)
        
        ttk.Label(param_frame, text="Макс. итераций:").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.ent_maxiter = ttk.Entry(param_frame, width=10)
        self.ent_maxiter.insert(0, "100")
        self.ent_maxiter.grid(row=3, column=1, padx=5, pady=2)
        
        # Начальное приближение
        ttk.Label(param_frame, text="Начальное приближение:").grid(row=4, column=0, sticky=tk.W, pady=2)
        self.cb_init = ttk.Combobox(param_frame, values=["Случайное", "Нулевое", "Единичное"], 
                                     state="readonly", width=15)
        self.cb_init.current(0)
        self.cb_init.grid(row=4, column=1, padx=5, pady=2)
        
        # Кнопки управления
        btn_frame = ttk.Frame(left_panel)
        btn_frame.pack(fill=tk.X, pady=5)
        
        self.btn_run = ttk.Button(btn_frame, text="▶ Запустить решение", command=self._start_calculation)
        self.btn_run.pack(fill=tk.X, pady=2)
        
        ttk.Button(btn_frame, text="💾 Сохранить результаты", command=self._save_results).pack(fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="📊 Экспорт в CSV", command=self._export_to_csv).pack(fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="💿 Сохранить конфиг", command=self._save_config).pack(fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="📂 Загрузить конфиг", command=self._load_config).pack(fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="🔄 Обновить систему", command=self._show_initial_system).pack(fill=tk.X, pady=2)
        
        # Прогресс-бар
        progress_frame = ttk.LabelFrame(left_panel, text="Прогресс вычислений", padding=5)
        progress_frame.pack(fill=tk.X, pady=5)
        
        self.progress = ttk.Progressbar(progress_frame, mode='determinate', length=300)
        self.progress.pack(fill=tk.X)
        self.progress_label = ttk.Label(progress_frame, text="Готов к работе", font=('Helvetica', 9))
        self.progress_label.pack(pady=2)

        # ПРАВАЯ ПАНЕЛЬ - Результаты и графики
        right_panel = ttk.Frame(middle_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        # Вкладки для результатов
        notebook = ttk.Notebook(right_panel)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        # Вкладка 1: Текстовые результаты
        self.res_tab = ttk.Frame(notebook)
        notebook.add(self.res_tab, text="📋 Результаты вычислений")
        
        self.res_text = scrolledtext.ScrolledText(self.res_tab, font=("Consolas", 10), state=tk.DISABLED)
        self.res_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Вкладка 2: Графики сходимости
        self.plot_tab = ttk.Frame(notebook)
        notebook.add(self.plot_tab, text="📊 Графики сходимости")
        
        self.fig = Figure(figsize=(6, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, self.plot_tab)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Вкладка 3: Статистика
        self.stats_tab = ttk.Frame(notebook)
        notebook.add(self.stats_tab, text="📈 Статистика")
        
        self.stats_text = scrolledtext.ScrolledText(self.stats_tab, font=("Consolas", 10), state=tk.DISABLED)
        self.stats_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def _validate_inputs(self):
        """Проверяет корректность входных данных"""
        try:
            n = int(self.ent_dim.get())
            if n < 2 or n > 100:
                raise ValueError("Размерность должна быть от 2 до 100")
            
            num = int(self.ent_num.get())
            if num < 1 or num > 1000:
                raise ValueError("Количество систем должно быть от 1 до 1000")
            
            tol = float(self.ent_tol.get())
            if tol <= 0 or tol >= 1:
                raise ValueError("Точность должна быть в диапазоне (0, 1)")
            
            max_iter = int(self.ent_maxiter.get())
            if max_iter < 1 or max_iter > 10000:
                raise ValueError("Макс. итераций должно быть от 1 до 10000")
            
            return True
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", f"Неверный параметр:\n{str(e)}")
            return False

    def _show_initial_system(self):
        """Отображает систему уравнений в интерфейсе"""
        try:
            n = int(self.ent_dim.get())
        except ValueError:
            messagebox.showerror("Ошибка", "Неверная размерность системы")
            return
        
        np.random.seed(42)
        constants = np.random.uniform(0.3, 0.7, size=n)
        system = TrigonometricSystem(n, constants)
        
        # Включаем редактирование, обновляем, выключаем
        self.sys_text.config(state=tk.NORMAL)
        self.sys_text.delete(1.0, tk.END)
        self.sys_text.insert(tk.END, system.get_equations_text())
        self.sys_text.config(state=tk.DISABLED)
        
        # Сохраняем для дальнейшего использования
        self.current_constants = constants

    def _start_calculation(self):
        """Запускает вычисления в отдельном потоке"""
        # Проверяем входные данные
        if not self._validate_inputs():
            return
        
        self.btn_run.config(state=tk.DISABLED)
        
        # Очищаем результаты
        self.res_text.config(state=tk.NORMAL)
        self.res_text.delete(1.0, tk.END)
        self.res_text.config(state=tk.DISABLED)
        
        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.config(state=tk.DISABLED)
        
        self.progress['value'] = 0
        self.progress_label.config(text="Инициализация вычислений...")
        self.root.update()
        
        # Запускаем в потоке
        threading.Thread(target=self._run_solver, daemon=True).start()

    def _run_solver(self):
        """Основной метод решения (выполняется в потоке)"""
        try:
            n = int(self.ent_dim.get())
            num_sys = int(self.ent_num.get())
            tol = float(self.ent_tol.get())
            max_iter = int(self.ent_maxiter.get())
            init_type = self.cb_init.get()
        except ValueError as e:
            self.root.after(0, lambda: messagebox.showerror("Ошибка", f"Неверный параметр: {e}"))
            self.root.after(0, self._reset_ui)
            return
        
        # Генерируем задачи
        np.random.seed(int(time.time()))
        constants_base = np.random.uniform(0.3, 0.7, size=n)
        tasks = []
        
        for i in range(num_sys):
            c = constants_base + np.random.uniform(-0.05, 0.05, size=n)
            
            # Выбираем начальное приближение
            if init_type == "Нулевое":
                x0 = np.zeros(n)
            elif init_type == "Единичное":
                x0 = np.ones(n) * 0.1
            else:  # Случайное
                x0 = np.random.uniform(-0.5, 0.5, size=n)
            
            tasks.append((n, c, x0, tol, max_iter, i+1))
        
        # Замеряем время
        t0 = time.time()
        
        # Решаем системы
        def progress_callback(completed, total):
            progress = (completed / total) * 100
            self.root.after(0, lambda: self._update_progress(progress, completed, total))
        
        results = self.distributed.solve_multiple(tasks, progress_callback)
        elapsed = time.time() - t0
        
        # Обрабатываем результаты
        self.results_data = results
        self.root.after(0, lambda: self._display_results(results, elapsed, n, num_sys, tol))
        self.root.after(0, lambda: self._update_statistics(results, elapsed))
        self.root.after(0, self._plot_convergence)
        self.root.after(0, self._reset_ui)

    def _update_progress(self, progress, completed, total):
        """Обновляет прогресс-бар"""
        self.progress['value'] = progress
        self.progress_label.config(text=f"Решено систем: {completed} из {total} ({progress:.0f}%)")

    def _display_results(self, results, elapsed, n, num_sys, tol):
        """Отображает результаты в текстовом виде"""
        lines = []
        lines.append("=" * 80)
        lines.append("ОТЧЕТ О РАБОТЕ РАСПРЕДЕЛЕННОЙ СИСТЕМЫ РЕШЕНИЯ УРАВНЕНИЙ")
        lines.append("=" * 80)
        lines.append(f"Дата и время: {time.strftime('%d.%m.%Y %H:%M:%S')}")
        lines.append(f"Размерность системы: {n} × {n}")
        lines.append(f"Количество решаемых систем: {num_sys}")
        lines.append(f"Число рабочих процессов: 4")
        lines.append(f"Требуемая точность: {tol:.2e}")
        lines.append(f"Общее время вычислений: {elapsed:.4f} сек")
        lines.append("=" * 80)
        lines.append("")
        
        converged_count = 0
        total_iterations = 0
        
        for res in results:
            sys_id = res['system_id']
            status = "СХОДИМОСТЬ ДОСТИГНУТА ✓" if res['converged'] else "НЕ СХОДИТСЯ ✗"
            
            lines.append(f"СИСТЕМА №{sys_id}")
            lines.append("-" * 40)
            lines.append(f"Статус: {status}")
            
            if res['converged']:
                converged_count += 1
                total_iterations += res['iterations']
                
                sol_fmt = ", ".join([f"{v:8.6f}" for v in res['solution']])
                lines.append(f"Решение:  [{sol_fmt}]")
                lines.append(f"Число итераций: {res['iterations']}")
                lines.append(f"Норма невязки ||F||: {res['residual']:.2e}")
            else:
                lines.append(f"Ошибка: {res.get('error', 'Неизвестная')}")
            
            lines.append("")
        
        # Итоговая статистика
        lines.append("=" * 80)
        lines.append("ИТОГОВАЯ СТАТИСТИКА")
        lines.append("=" * 80)
        lines.append(f"Всего систем: {num_sys}")
        lines.append(f"Успешно решено: {converged_count} ({100*converged_count/num_sys:.1f}%)")
        lines.append(f"Не сошлось: {num_sys - converged_count}")
        if converged_count > 0:
            lines.append(f"Среднее число итераций: {total_iterations/converged_count:.2f}")
        lines.append(f"Общее время: {elapsed:.4f} сек")
        lines.append(f"Среднее время на систему: {elapsed/num_sys:.4f} сек")
        lines.append("=" * 80)
        
        # Выводим в текстовое поле (с включением/выключением редактирования)
        self.res_text.config(state=tk.NORMAL)
        self.res_text.delete(1.0, tk.END)
        self.res_text.insert(tk.END, "\n".join(lines))
        self.res_text.config(state=tk.DISABLED)
        
        # Дублируем в консоль
        print("\n".join(lines))

    def _update_statistics(self, results, elapsed):
        """Обновляет вкладку статистики"""
        stats = []
        stats.append("ДЕТАЛЬНАЯ СТАТИСТИКА ПО КАЖДОЙ СИСТЕМЕ\n")
        stats.append(f"{'Система':<10} {'Статус':<20} {'Итерации':<12} {'Невязка':<15} {'Время (сек)':<12}")
        stats.append("-" * 70)
        
        residuals = []
        iterations = []
        
        for res in results:
            sys_id = res['system_id']
            status = "Сходимость" if res['converged'] else "Расходимость"
            iters = res['iterations']
            resid = res['residual']
            
            residuals.append(resid)
            if res['converged']:
                iterations.append(iters)
            
            stats.append(f"{sys_id:<10} {status:<20} {iters:<12} {resid:<15.2e} {elapsed/len(results):<12.4f}")
        
        stats.append("\n\nСТАТИСТИЧЕСКИЕ ХАРАКТЕРИСТИКИ\n")
        stats.append(f"Минимальная невязка: {min(residuals):.2e}")
        stats.append(f"Максимальная невязка: {max(residuals):.2e}")
        stats.append(f"Средняя невязка: {np.mean(residuals):.2e}")
        stats.append(f"Медианная невязка: {np.median(residuals):.2e}")
        
        if iterations:
            stats.append(f"\nМин. итераций: {min(iterations)}")
            stats.append(f"Макс. итераций: {max(iterations)}")
            stats.append(f"Среднее итераций: {np.mean(iterations):.2f}")
            stats.append(f"Стд. отклонение: {np.std(iterations):.2f}")
        
        # Обновляем с включением/выключением редактирования
        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(tk.END, "\n".join(stats))
        self.stats_text.config(state=tk.DISABLED)

    def _plot_convergence(self):
        """Строит графики сходимости"""
        self.fig.clear()
        
        if not self.results_data:
            return
        
        # Создаем подграфики
        ax1 = self.fig.add_subplot(211)
        ax2 = self.fig.add_subplot(212)
        
        # График 1: Невязки по итерациям для всех систем
        for res in self.results_data:
            if res['converged'] and 'history' in res:
                history = res['history']
                ax1.semilogy(history['iterations'], history['residuals'], 'o-', 
                            label=f"Система {res['system_id']}", alpha=0.7)
        
        ax1.set_xlabel('Номер итерации')
        ax1.set_ylabel('Норма невязки ||F||')
        ax1.set_title('Сходимость метода Ньютона')
        ax1.legend(loc='upper right', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # График 2: Гистограмма числа итераций
        iterations = [res['iterations'] for res in self.results_data if res['converged']]
        if iterations:
            ax2.hist(iterations, bins=len(set(iterations)), edgecolor='black', alpha=0.7)
            ax2.set_xlabel('Число итераций')
            ax2.set_ylabel('Количество систем')
            ax2.set_title('Распределение систем по числу итераций')
            ax2.grid(True, alpha=0.3, axis='y')
        
        self.fig.tight_layout()
        self.canvas.draw()

    def _save_results(self):
        """Сохраняет результаты в файл"""
        if not self.results_data:
            messagebox.showwarning("Предупреждение", "Нет результатов для сохранения")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Текстовые файлы", "*.txt"), ("Все файлы", "*.*")],
            title="Сохранить результаты"
        )
        
        if filename:
            try:
                content = self.res_text.get(1.0, tk.END)
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(content)
                messagebox.showinfo("Успех", f"Результаты сохранены в файл:\n{filename}")
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось сохранить файл:\n{e}")

    def _export_to_csv(self):
        """Экспортирует результаты в CSV"""
        if not self.results_data:
            messagebox.showwarning("Предупреждение", "Нет результатов для экспорта")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV файлы", "*.csv"), ("Все файлы", "*.*")],
            title="Экспорт в CSV"
        )
        
        if filename:
            try:
                with open(filename, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(['Система', 'Статус', 'Итерации', 'Невязка', 'Время (сек)'])
                    for res in self.results_data:
                        writer.writerow([
                            res['system_id'],
                            'Сходимость' if res['converged'] else 'Расходимость',
                            res['iterations'],
                            f"{res['residual']:.2e}",
                            ''
                        ])
                messagebox.showinfo("Успех", f"Данные экспортированы в CSV:\n{filename}")
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось экспортировать файл:\n{e}")

    def _save_config(self):
        """Сохраняет конфигурацию в JSON"""
        config = {
            'dimension': self.ent_dim.get(),
            'num_systems': self.ent_num.get(),
            'tolerance': self.ent_tol.get(),
            'max_iterations': self.ent_maxiter.get(),
            'initial_approximation': self.cb_init.get()
        }
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON файлы", "*.json"), ("Все файлы", "*.*")],
            title="Сохранить конфигурацию"
        )
        
        if filename:
            try:
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(config, f, indent=2, ensure_ascii=False)
                messagebox.showinfo("Успех", f"Конфигурация сохранена:\n{filename}")
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось сохранить конфигурацию:\n{e}")

    def _load_config(self):
        """Загружает конфигурацию из JSON"""
        filename = filedialog.askopenfilename(
            filetypes=[("JSON файлы", "*.json"), ("Все файлы", "*.*")],
            title="Загрузить конфигурацию"
        )
        
        if filename:
            try:
                with open(filename, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                
                self.ent_dim.delete(0, tk.END)
                self.ent_dim.insert(0, config.get('dimension', '8'))
                
                self.ent_num.delete(0, tk.END)
                self.ent_num.insert(0, config.get('num_systems', '6'))
                
                self.ent_tol.delete(0, tk.END)
                self.ent_tol.insert(0, config.get('tolerance', '1e-8'))
                
                self.ent_maxiter.delete(0, tk.END)
                self.ent_maxiter.insert(0, config.get('max_iterations', '100'))
                
                init_type = config.get('initial_approximation', 'Случайное')
                if init_type in ["Случайное", "Нулевое", "Единичное"]:
                    self.cb_init.set(init_type)
                
                messagebox.showinfo("Успех", f"Конфигурация загружена:\n{filename}")
                self._show_initial_system()
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось загрузить конфигурацию:\n{e}")

    def _reset_ui(self):
        """Сбрасывает UI в исходное состояние"""
        self.btn_run.config(state=tk.NORMAL)
        self.progress_label.config(text="Вычисления завершены")

    def run(self):
        """Запускает приложение"""
        self.root.mainloop()

# =============================================================================
# ЗАПУСК ПРИЛОЖЕНИЯ
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("РАСПРЕДЕЛЕННАЯ СИСТЕМА РЕШЕНИЯ ТРИГОНОМЕТРИЧЕСКИХ УРАВНЕНИЙ")
    print("Метод Ньютона для систем нелинейных уравнений")
    print("=" * 60)
    print("\nЗапуск графического интерфейса...\n")
    
    app = SolverApp()
    app.run()