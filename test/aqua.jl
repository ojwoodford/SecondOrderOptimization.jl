using SecondOrderOptimization, Aqua, Test

@testset "Aqua" begin
    Aqua.test_all(SecondOrderOptimization)
end
