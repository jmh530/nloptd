import nloptd;
import nloptd.raw : NLOPT_INVALID_ARGS;
import std.stdio : writeln;

void main()
{
    auto opt = Optimizer(Algorithm.lnNelderMead, 1);
    opt.setMinObjective((x, grad) => x[0] * x[0]);
    enum lower = -1.0, upper = 1.0;
    opt.setLowerBounds(lower);
    opt.setUpperBounds(upper);
    opt.setXTolAbs(1e-8);
    opt.setMaxEvaluations(100);

    foreach (start; [0.5, 2.0, -0.5])
    {
        double[1] point = [start];
        try
        {
            auto result = opt.optimizeInPlace(point[]);
            writeln("Start ", start, ": ", result.termination, ", x = ", point[0]);
        }
        catch (NloptException e)
        {
            if (e.code == NLOPT_INVALID_ARGS && (start < lower || start > upper))
                writeln("Skipping start ", start, ": ", e.msg);
            else
                throw e;
        }
    }
}
