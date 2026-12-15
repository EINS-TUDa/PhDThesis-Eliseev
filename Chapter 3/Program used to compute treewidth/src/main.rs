//! Treewidth of a graph in PACE GR format, computed with `arboretum-td`.
//!
//! Usage:
//!   compute_treewidth <path-to-graph.gr>              exact mode with preprocessing
//!   compute_treewidth <path-to-graph.gr> nopreproc    exact mode with disabled preprocessing
//!   compute_treewidth <path-to-graph.gr> heuristic    heuristic mode with preprocessing
//!
//! Exact mode mirrors arboretum's own exact solver (preprocessing + Tamaki's PID algorithm on the atoms) with seed 0.
//! Heuristic mode runs arboretum's solver with preprocessing and tabu local search on the atoms, with seed 0.
//! The whole run is time-limited via arboretum's timeout mechanism.
//! If the solver times out, the achieved lower and upper bounds on the treewidth are printed in both modes.

use std::collections::BTreeSet;
use std::convert::TryFrom;
use std::fmt::Display;
use std::fs::File;
use std::io::BufReader;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use arboretum_td::exact::TamakiPid;
use arboretum_td::graph::{BaseGraph, HashMapGraph, MutableGraph};
use arboretum_td::io::PaceReader;
use arboretum_td::solver::{AlgorithmTypes, AtomSolver, AtomSolverType, ComputationResult, Solver};
use arboretum_td::tree_decomposition::TreeDecomposition;
use arboretum_td::SafeSeparatorLimits;

/// Time limit for the whole run, in seconds.
const TIME_LIMIT_SECS: u64 = 3600;

/// Seed for every randomised part of arboretum.
const SEED: u64 = 0;

/// Largest lower bound on the treewidth proven by any TamakiPid call.
static TAMAKI_LOWER_BOUND: AtomicUsize = AtomicUsize::new(0);

/// Stack size for the worker thread.
/// arboretum's graph routines recurse deeply on large graphs and overflow the default 1 MB main-thread stack on Windows.
/// Stack memory is only committed as it is used.
const STACK_SIZE: usize = 1 << 31;



#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Exact,
    Heuristic,
}

impl Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Mode::Exact => write!(f, "exact"),
            Mode::Heuristic => write!(f, "heuristic"),
        }
    }
}



#[derive(Clone, Copy, PartialEq, Eq)]
enum Preprocessing {
    Full,
    Disabled,
}

impl Display for Preprocessing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Preprocessing::Full => write!(f, "enabled"),
            Preprocessing::Disabled => write!(f, "disabled"),
        }
    }
}



fn main() -> ExitCode {
    let start = Instant::now();
    std::thread::Builder::new()
        .name("compute_treewidth".into())
        .stack_size(STACK_SIZE)
        .spawn(move || run(start))
        .expect("failed to spawn worker thread")
        .join()
        .unwrap_or(ExitCode::FAILURE)
}



fn run(start: Instant) -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let (path, mode, preproc) = match args.len() {
        2 => (&args[1], Mode::Exact, Preprocessing::Full),
        3 if args[2] == "heuristic" => (&args[1], Mode::Heuristic, Preprocessing::Full),
        3 if args[2] == "nopreproc" => (&args[1], Mode::Exact, Preprocessing::Disabled),
        _ => {
            eprintln!("Usage: {} <graph.gr> [heuristic|nopreproc]", args[0]);
            return ExitCode::FAILURE;
        }
    };

    // The timer covers the whole run, including reading the graph.
    // `initialize_timeout(s)` fires once the elapsed whole seconds exceed `s`,
    // so passing LIMIT - 1 makes it fire after exactly LIMIT seconds.
    arboretum_td::timeout::initialize_timeout(TIME_LIMIT_SECS - 1);

    let graph = match read_graph(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("Error: cannot read '{}': {}", path, e);
            return ExitCode::FAILURE;
        }
    };
    let vertex_count = graph.order();
    let edge_count = graph.vertices().map(|v| graph.degree(v)).sum::<usize>() / 2;

    println!("Mode: {}", mode);
    println!("Preprocessing: {}", preproc);
    println!("Time limit: {} s", TIME_LIMIT_SECS);
    println!("Vertices: {}", vertex_count);
    println!("Edges: {}", edge_count);

    if vertex_count == 0 {
        println!("Status: finished");
        println!("Treewidth: -1");
        print_runtime(start);
        return ExitCode::SUCCESS;
    }

    let width = match mode {
        Mode::Exact => solve_exact(&graph, preproc),
        Mode::Heuristic => solve_heuristic(&graph),
    };
    let width = match width {
        Ok(w) => w,
        Err(e) => {
            eprintln!("Error: {}", e);
            return ExitCode::FAILURE;
        }
    };

    if !arboretum_td::timeout::timeout() {
        println!("Status: finished");
        match mode {
            Mode::Exact => println!("Treewidth: {}", width),
            Mode::Heuristic => println!("Treewidth upper bound: {}", width),
        }
    } else {
        // Lower bound: the best of minor-min-width and, in exact mode,
        // whatever TamakiPid managed to prove before the timeout.
        let lower = minor_min_width(&graph)
            .max(TAMAKI_LOWER_BOUND.load(Ordering::SeqCst));
        match lower.cmp(&width) {
            std::cmp::Ordering::Less => {
                println!("Status: timeout");
                println!("Treewidth lower bound: {}", lower);
                println!("Treewidth upper bound: {}", width);
            }
            std::cmp::Ordering::Equal => {
                println!("Status: timeout, bounds match");
                println!("Treewidth: {}", width);
            }
            std::cmp::Ordering::Greater => {
                eprintln!("Error: lower bound on the treewidth is greater than the width of an achieved tree decomposition.");
                return ExitCode::FAILURE;
            }
        }
    }

    print_runtime(start);
    ExitCode::SUCCESS
}



fn read_graph(path: &str) -> std::io::Result<HashMapGraph> {
    let file = File::open(path)?;
    HashMapGraph::try_from(PaceReader(BufReader::new(file)))
}



/// Exact mode: arboretum's exact solver.
/// Returns the width of the verified tree decomposition.
fn solve_exact(graph: &HashMapGraph, preproc: Preprocessing) -> Result<usize, String> {
    let algorithms = AlgorithmTypes::default().atom_solver(AtomSolverType::Custom(tamaki_atom));
    let td = Solver::default()
        .algorithm_types(algorithms)
        .safe_separator_limits(
            match preproc {
                Preprocessing::Full => SafeSeparatorLimits::default(),
                Preprocessing::Disabled => SafeSeparatorLimits::skip_all(),
            }
        )
        .apply_reduction_rules(preproc == Preprocessing::Full)
        .seed(Some(SEED))
        .solve(graph);
    checked_width(&td, graph)
}



/// Atom solver for exact mode: `AtomSolverType::Tamaki` + recording the lower bound TamakiPid proves.
/// Every value recorded is a valid lower bound on the treewidth of the whole graph.
/// TamakiPid starts from the solver's current global lower bound and only raises its target width after showing
/// that the atom has no decomposition of that width, and the treewidth of an atom of a safe separator is at most
/// the treewidth of the whole graph.
/// The upper bound never changes, so it's never memorised or modified.
fn tamaki_atom(graph: &HashMapGraph, lowerbound: usize, upperbound: usize) -> ComputationResult {
    let result = TamakiPid::with_bounds(graph, lowerbound, upperbound).compute();
    let proven = match &result {
        ComputationResult::ComputedTreeDecomposition(td) => td.max_bag_size.saturating_sub(1),
        ComputationResult::Bounds(b) => b.lowerbound,
    };
    TAMAKI_LOWER_BOUND.fetch_max(proven, Ordering::SeqCst);
    result
}



/// Heuristic mode: arboretum's `Solver` with all its preprocessing enabled
/// (reduction rules and every kind of safe separator, with default limits, as
/// in exact mode with preprocessing) and tabu local search as the atom solver.
/// `Solver` handles connected components itself, so the result is a single
/// tree decomposition of the whole graph.
/// Returns the width of the verified tree decomposition.
fn solve_heuristic(graph: &HashMapGraph) -> Result<usize, String> {
    let algorithms = AlgorithmTypes::default().atom_solver(AtomSolverType::TabuLocalSearch);
    let td = Solver::default()
        .algorithm_types(algorithms)
        .safe_separator_limits(SafeSeparatorLimits::default())
        .apply_reduction_rules(true)
        .seed(Some(SEED))
        .solve(graph);
    checked_width(&td, graph)
}



fn checked_width(td: &TreeDecomposition, graph: &HashMapGraph) -> Result<usize, String> {
    td.verify(graph)
        .map_err(|e| format!("invalid tree decomposition: {}", e))?;
    Ok(td.max_bag_size.saturating_sub(1))
}



/// MinorMinWidth lower bound.
/// Same algorithm as `arboretum_td::lowerbound::MinorMinWidth` but doesn't return 0 as soon as the global timeout has fired.
fn minor_min_width(graph: &HashMapGraph) -> usize {
    let mut g = graph.clone();
    let mut queue: BTreeSet<(usize, usize)> = g
        .vertices()
        .filter(|&v| g.degree(v) > 0)
        .map(|v| (g.degree(v), v))
        .collect();
    let mut lb = 0;

    while let Some((deg, v)) = queue.pop_first() {
        lb = lb.max(deg);
        let u = g
            .neighborhood(v)
            .min_by_key(|&w| (g.degree(w), w))
            .expect("vertex in queue has a neighbour");

        // Contracting v into u changes the degrees of u and of v's neighbours.
        let affected: Vec<usize> = g.neighborhood(v).collect();
        for &w in &affected {
            queue.remove(&(g.degree(w), w));
        }
        g.contract(v, u);
        for &w in &affected {
            let d = g.degree(w);
            if d > 0 {
                queue.insert((d, w));
            }
        }
    }
    lb
}



fn print_runtime(start: Instant) {
    println!("Runtime: {:.3} s", start.elapsed().as_secs_f64());
}
