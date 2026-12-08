using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using NEAT.Net.Abstrations;
using NEAT.Net.Abstrations.Enums;
using NEAT.Net.Abstrations.Interfaces;
using NEAT.Net.HyperNeat;
using Xunit;
using ActivationTypes = ANN.Net.Abstractions.Enums.ActivationTypes;

namespace NEAT.Net.Tests
{
    [Collection(RandomCollection.Name)]
    public class HyperNeatTests
    {
        /// <summary>
        /// Index of the bias in <see cref="Set"/>
        /// </summary>
        private const int Bias = -1;

        /// <summary>
        /// CPPN whose outputs are plain weighted sums of its inputs, every weight 0
        /// </summary>
        private static Genome LinearCppn(Substrate substrate)
        {
            NeatSettings settings = Substrate.CreateCppnSettings();
            settings.OutputActivations = new List<ActivationTypes> { ActivationTypes.Identity };
            Genome cppn = substrate.CreateCppn(new InnovationGenerator(), settings);
            foreach (IConnectionGene connection in cppn.Connections.Values) connection.Weight = 0;
            return cppn;
        }

        /// <summary>
        /// Sets the weight from CPPN input <paramref name="input"/> (or <see cref="Bias"/>) to output <paramref name="output"/>
        /// </summary>
        private static void Set(IGenome cppn, int input, int output, float weight)
        {
            INodeGene source = input == Bias
                ? cppn.Nodes.Values.Single(x => x.Type == NodeType.Bias)
                : cppn.Nodes.Values.Where(x => x.Type == NodeType.Input).OrderBy(x => x.Innovation).ElementAt(input);
            INodeGene target = cppn.Nodes.Values.Where(x => x.Type == NodeType.Output).OrderBy(x => x.Innovation).ElementAt(output);
            cppn.Connections.Values.Single(x => x.Input == source && x.Output == target).Weight = weight;
        }

        private static Dictionary<(uint From, uint To), float> Weights(GraphNetworkSettings settings)
        {
            return settings.Connections.ToDictionary(x => (x.FromNode, x.ToNode), x => (float)x.Weight);
        }

        [Fact]
        public void Layers_SpreadTheirNodesFromMinusOneToOne()
        {
            SubstrateLayer line = SubstrateLayer.Line(3, ActivationTypes.Identity, 0.5f);
            Assert.Equal(new[] { new[] { -1f, 0.5f }, new[] { 0f, 0.5f }, new[] { 1f, 0.5f } }, line.Positions);
            Assert.Equal(ActivationTypes.Identity, line.Activation);

            Assert.Equal(new[] { 0f }, SubstrateLayer.Line(1).Positions.Single());

            SubstrateLayer grid = SubstrateLayer.Grid(3, 2, null, -1);
            Assert.Equal(new[]
            {
                new[] { -1f, -1f, -1f }, new[] { 0f, -1f, -1f }, new[] { 1f, -1f, -1f },
                new[] { -1f, 1f, -1f }, new[] { 0f, 1f, -1f }, new[] { 1f, 1f, -1f }
            }, grid.Positions);
            Assert.Null(grid.Activation);

            // positions are copied
            var position = new[] { 1f, 2f };
            var layer = new SubstrateLayer(new[] { position });
            position[0] = 5;
            Assert.Equal(1f, layer.Positions[0][0]);
        }

        [Fact]
        public void Queries_GiveTheCppnTheCoordinatesTheirDifferencesAndTheDistance()
        {
            var substrate = new Substrate(SubstrateLayer.Line(3, null, -1), SubstrateLayer.Line(2, null, 1));
            Assert.Equal(7, substrate.CppnInputCount);
            Assert.Equal(3, substrate.CppnOutputCount);

            for (int input = 0; input < substrate.CppnInputCount; input++)
            {
                Genome cppn = LinearCppn(substrate);
                Set(cppn, input, 0, 0.25f);
                Set(cppn, Bias, 2, 1);   // every connection is expressed
                Dictionary<(uint, uint), float> weights = Weights(substrate.ToGraphSettings(cppn));

                for (int s = 0; s < 3; s++)
                {
                    for (int t = 0; t < 2; t++)
                    {
                        float[] source = substrate.Layers[0].Positions[s], target = substrate.Layers[1].Positions[t];
                        float[] query =
                        {
                            source[0], source[1], target[0], target[1], target[0] - source[0], target[1] - source[1],
                            MathF.Sqrt(MathF.Pow(target[0] - source[0], 2) + MathF.Pow(target[1] - source[1], 2))
                        };

                        // inputs are nodes 0 to 2, the bias node 3, the outputs 4 and 5
                        Assert.Equal(0.25f * query[input] * substrate.MaxWeight, weights[((uint)s, (uint)(4 + t))], 5);
                    }
                }
            }
        }

        [Fact]
        public void OptionalInputs_CanBeLeftOut()
        {
            var substrate = new Substrate(SubstrateLayer.Line(3), SubstrateLayer.Line(2)) { DeltaInputs = false, DistanceInput = false };
            Assert.Equal(2, substrate.CppnInputCount);

            substrate.DistanceInput = true;
            Genome cppn = LinearCppn(substrate);
            Set(cppn, 2, 0, 0.5f);   // the distance follows the coordinates directly
            Set(cppn, Bias, 2, 1);
            Dictionary<(uint, uint), float> weights = Weights(substrate.ToGraphSettings(cppn));

            Assert.Equal(0.5f * 2 * substrate.MaxWeight, weights[(0, 5)], 5);   // from x = -1 to x = 1
            Assert.Equal(0.5f * 1 * substrate.MaxWeight, weights[(1, 5)], 5);
            Assert.Equal(0f, weights[(2, 5)], 5);
        }

        [Fact]
        public void ClassicThreshold_LeavesOutSmallWeightsAndScalesTheRest()
        {
            var substrate = new Substrate(SubstrateLayer.Line(3), SubstrateLayer.Line(1)) { LinkExpressionOutput = false, MaxWeight = 4 };
            Assert.Equal(2, substrate.CppnOutputCount);

            Genome cppn = LinearCppn(substrate);
            Set(cppn, 0, 0, 0.5f);   // x of the source: -0.5, 0 and 0.5
            Dictionary<(uint, uint), float> weights = Weights(substrate.ToGraphSettings(cppn));

            Assert.Equal(-(0.5f - 0.2f) / 0.8f * 4, weights[(0, 4)], 5);
            Assert.False(weights.ContainsKey((1, 4)));
            Assert.Equal((0.5f - 0.2f) / 0.8f * 4, weights[(2, 4)], 5);

            // outputs beyond 1 give the largest weight
            Set(cppn, 0, 0, 3);
            weights = Weights(substrate.ToGraphSettings(cppn));
            Assert.Equal(-4f, weights[(0, 4)], 5);
            Assert.Equal(4f, weights[(2, 4)], 5);

            substrate.WeightThreshold = 0;
            Set(cppn, 0, 0, 0.5f);
            weights = Weights(substrate.ToGraphSettings(cppn));
            Assert.Equal(2f, weights[(2, 4)], 5);
        }

        [Fact]
        public void LinkExpression_DecidesWhichConnectionsExist()
        {
            var substrate = new Substrate(SubstrateLayer.Line(3), SubstrateLayer.Line(3));
            Genome cppn = LinearCppn(substrate);
            Set(cppn, Bias, 0, 0.1f);   // a weight below the classic threshold
            Set(cppn, 2, 2, 1);         // expressed where the target is to the right of the source (x2 - x1 > 0)

            GraphNetworkSettings settings = substrate.ToGraphSettings(cppn);
            Dictionary<(uint, uint), float> weights = Weights(settings);

            var expected = new[] { (0u, 5u), (0u, 6u), (1u, 6u) };
            Assert.Equal(expected.OrderBy(x => x), weights.Keys.Where(x => x.Item1 != 3).OrderBy(x => x));
            Assert.All(expected, x => Assert.Equal(0.1f * substrate.MaxWeight, weights[x], 5));
        }

        [Fact]
        public void Biases_AreQueriedFromTheOrigin()
        {
            var substrate = new Substrate(SubstrateLayer.Line(2, null, -1), SubstrateLayer.Line(3, null, 0), SubstrateLayer.Line(2, null, 1));
            Genome cppn = LinearCppn(substrate);
            Set(cppn, 2, 1, 0.5f);    // bias: x of the target
            Set(cppn, 6, 1, 0.25f);   // + distance from the origin
            Set(cppn, Bias, 2, 1);

            GraphNetworkSettings settings = substrate.ToGraphSettings(cppn);
            Assert.Single(settings.Nodes, x => x.Type == ANN.Net.Abstractions.Enums.NodeType.BIAS && x.Id == 2);
            Dictionary<(uint, uint), float> weights = Weights(settings);

            uint node = 3;
            foreach (float[] target in substrate.Layers.Skip(1).SelectMany(x => x.Positions))
            {
                float expected = ((0.5f * target[0]) + (0.25f * MathF.Sqrt((target[0] * target[0]) + (target[1] * target[1])))) * substrate.MaxWeight;
                Assert.Equal(expected, weights[(2, node++)], 5);
            }

            Assert.Equal(5, settings.Connections.Count(x => x.FromNode == 2));

            // without biases the expression output moves up and there is no bias node
            substrate.Biases = false;
            Assert.Equal(2, substrate.CppnOutputCount);
            cppn = LinearCppn(substrate);
            Set(cppn, Bias, 1, 1);
            settings = substrate.ToGraphSettings(cppn);
            Assert.DoesNotContain(settings.Nodes, x => x.Type == ANN.Net.Abstractions.Enums.NodeType.BIAS);
            Assert.Equal(substrate.ConnectionCount, settings.Connections.Count);
        }

        [Fact]
        public void Connections_KeepTheirIdsWhicheverExist()
        {
            var substrate = new Substrate(SubstrateLayer.Line(2), SubstrateLayer.Line(3), SubstrateLayer.Line(2));
            substrate.LayerConnections.Add(new SubstrateConnection(0, 2));
            Assert.Equal(16, substrate.ConnectionCount);

            Genome all = LinearCppn(substrate);
            Set(all, Bias, 2, 1);
            Genome some = LinearCppn(substrate);
            Set(some, 2, 2, 1);   // only to the right

            GraphNetworkSettings first = substrate.ToGraphSettings(all), second = substrate.ToGraphSettings(some);
            Assert.Equal(16 + 5, first.Connections.Count);
            Assert.True(second.Connections.Count < first.Connections.Count);
            Assert.Equal(Enumerable.Range(0, 21).Select(x => (uint)x), first.Connections.Select(x => x.Id));

            Dictionary<uint, (uint, uint)> ends = first.Connections.ToDictionary(x => x.Id, x => (x.FromNode, x.ToNode));
            Assert.All(second.Connections, x => Assert.Equal(ends[x.Id], (x.FromNode, x.ToNode)));

            // the skip connections from the inputs (0, 1) to the outputs (6, 7) exist
            Assert.Contains(first.Connections, x => x.FromNode == 1 && x.ToNode == 6);
        }

        [Fact]
        public void Networks_ComputeTheWeightsOfTheCppn()
        {
            var substrate = new Substrate(SubstrateLayer.Line(2), SubstrateLayer.Line(1, ActivationTypes.Identity));
            Genome cppn = LinearCppn(substrate);
            Set(cppn, 0, 0, 0.5f);       // weights -1.5 and 1.5
            Set(cppn, Bias, 1, 0.2f);    // bias 0.6
            Set(cppn, Bias, 2, 1);

            IGraphNetwork network = substrate.ToNetwork(cppn);
            ICompactNetwork compact = substrate.ToCompactNetwork(cppn);
            foreach (var (a, b) in new[] { (0.3f, -0.7f), (1f, 2f), (-2f, 0.5f) })
            {
                float expected = (-1.5f * a) + (1.5f * b) + 0.6f;
                Assert.Equal(expected, network.Propagate(a, b)[0], 4);
                Assert.Equal(expected, compact.Propagate(a, b)[0], 4);
            }

            // the network can be trained further
            Assert.NotEmpty(network.Optimizers);
        }

        [Fact]
        public void Layers_TakeTheActivationsOfTheSubstrate()
        {
            var substrate = new Substrate(SubstrateLayer.Line(2), SubstrateLayer.Line(2), SubstrateLayer.Line(1, ActivationTypes.Gaussian))
            {
                HiddenActivation = ActivationTypes.RELU,
                OutputActivation = ActivationTypes.Identity,
                InputActivation = ActivationTypes.HyperbolicTangens
            };

            GraphNetworkSettings settings = substrate.ToGraphSettings(LinearCppn(substrate));

            Assert.Equal(ActivationTypes.RELU, settings.HiddenActivationType);
            Assert.Equal(ActivationTypes.Identity, settings.OutputActivationType);
            Assert.Equal(ActivationTypes.HyperbolicTangens, settings.InputActivationType);
            Assert.Equal(ActivationTypes.Gaussian, settings.Nodes.Single(x => x.Type == ANN.Net.Abstractions.Enums.NodeType.OUTPUT).ActivationType);
            Assert.All(settings.Nodes.Where(x => x.Type == ANN.Net.Abstractions.Enums.NodeType.HIDDEN), x => Assert.Null(x.ActivationType));
        }

        [Fact]
        public void InvalidLayers_AreRejected()
        {
            Assert.Throws<ArgumentException>(() => new Substrate(SubstrateLayer.Line(2)));
            Assert.Throws<ArgumentException>(() => new Substrate(SubstrateLayer.Line(2), null));
            Assert.Throws<ArgumentException>(() => new Substrate(SubstrateLayer.Line(2), SubstrateLayer.Grid(2, 2)));
            Assert.Throws<ArgumentException>(() => new Substrate(new SubstrateLayer(new[] { Array.Empty<float>() }), SubstrateLayer.Line(1)));
            Assert.Throws<ArgumentException>(() => new SubstrateLayer(Array.Empty<float[]>()));
            Assert.Throws<ArgumentException>(() => new SubstrateLayer(new float[][] { null }));
            Assert.Throws<ArgumentOutOfRangeException>(() => SubstrateLayer.Line(0));
            Assert.Throws<ArgumentOutOfRangeException>(() => SubstrateLayer.Grid(2, 0));
        }

        [Fact]
        public void InvalidSettings_AreRejected()
        {
            static Substrate Valid() => new Substrate(SubstrateLayer.Line(2), SubstrateLayer.Line(2), SubstrateLayer.Line(1));
            Assert.Throws<ArgumentOutOfRangeException>(() => { Substrate x = Valid(); x.WeightThreshold = 1; x.Validate(); });
            Assert.Throws<ArgumentOutOfRangeException>(() => { Substrate x = Valid(); x.WeightThreshold = -0.1f; x.Validate(); });
            Assert.Throws<ArgumentOutOfRangeException>(() => { Substrate x = Valid(); x.MaxWeight = 0; x.Validate(); });
            Assert.Throws<ArgumentOutOfRangeException>(() => { Substrate x = Valid(); x.MaxWeight = float.NaN; x.Validate(); });
            Assert.Throws<ArgumentException>(() => { Substrate x = Valid(); x.LayerConnections.Add(new SubstrateConnection(2, 1)); x.Validate(); });
            Assert.Throws<ArgumentException>(() => { Substrate x = Valid(); x.LayerConnections.Add(new SubstrateConnection(1, 1)); x.Validate(); });
            Assert.Throws<ArgumentException>(() => { Substrate x = Valid(); x.LayerConnections.Add(new SubstrateConnection(0, 3)); x.Validate(); });
            Assert.Throws<ArgumentException>(() => { Substrate x = Valid(); x.LayerConnections.Add(new SubstrateConnection(-1, 1)); x.Validate(); });
            Assert.Throws<ArgumentException>(() => { Substrate x = Valid(); x.LayerConnections.Add(new SubstrateConnection(0, 1)); x.Validate(); });
            Valid().Validate();
        }

        [Fact]
        public void CppnsOfAnotherSubstrate_AreRejected()
        {
            var substrate = new Substrate(SubstrateLayer.Line(2), SubstrateLayer.Line(2), SubstrateLayer.Line(1)) { CppnSettings = null };
            Assert.Throws<ArgumentException>(substrate.Validate);
            substrate.CppnSettings = new Networks.PhenotypeSettings();

            var other = new Substrate(SubstrateLayer.Grid(2, 2), SubstrateLayer.Grid(2, 2));
            Assert.Throws<ArgumentException>(() => substrate.ToGraphSettings(other.CreateCppn(new InnovationGenerator())));
        }

        /// <summary>
        /// Binary patterns on an n × n grid, three in ten cells on
        /// </summary>
        private static float[][] Patterns(int n, int count, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, n * n).Select(_ => random.NextDouble() < 0.3 ? 1f : 0f).ToArray()).ToArray();
        }

        /// <summary>
        /// The pattern moved <paramref name="shift"/> cells to the right; cells moved in from the left are off
        /// </summary>
        private static float[] Shifted(float[] pattern, int n, int shift)
        {
            var target = new float[n * n];
            for (int y = 0; y < n; y++)
            {
                for (int x = shift; x < n; x++) target[(y * n) + x] = pattern[(y * n) + x - shift];
            }

            return target;
        }

        /// <summary>
        /// Fraction of output cells within 0.5 of the target
        /// </summary>
        private static float Accuracy(ICompactNetwork network, int n, int shift, float[][] patterns)
        {
            int correct = 0;
            foreach (float[] pattern in patterns)
            {
                float[] target = Shifted(pattern, n, shift);
                var outputs = new float[n * n];
                network.Propagate(pattern, outputs);
                correct += Enumerable.Range(0, outputs.Length).Count(i => Math.Abs(outputs[i] - target[i]) < 0.5f);
            }

            return correct / (float)(patterns.Length * n * n);
        }

        /// <summary>
        /// Moves patterns on a grid. Fitness: the square of the balanced accuracy (the mean of the outputs where the
        /// target is on and of 1 - the outputs where it is off), so that leaving every cell off scores low
        /// </summary>
        private sealed class ShiftEvaluator : HyperNeatEvaluator
        {
            private readonly float[][] patterns;
            private readonly int n, shift;

            public ShiftEvaluator(IGenome cppn, IInnovationGenerator generator, Substrate substrate, int n, int shift, float[][] patterns)
                : base(cppn, generator, substrate, 150)
            {
                this.n = n;
                this.shift = shift;
                this.patterns = patterns;
            }

            protected override float EvaluateNetwork(ICompactNetwork network, IGenome cppn)
            {
                double on = 0, off = 0;
                int onCount = 0, offCount = 0;
                var outputs = new float[n * n];
                foreach (float[] pattern in patterns)
                {
                    float[] target = Shifted(pattern, n, shift);
                    network.Propagate(pattern, outputs);
                    for (int i = 0; i < outputs.Length; i++)
                    {
                        float value = float.IsNaN(outputs[i]) ? 0.5f : outputs[i];
                        if (target[i] > 0.5f)
                        {
                            on += value;
                            onCount++;
                        }
                        else
                        {
                            off += 1 - value;
                            offCount++;
                        }
                    }
                }

                double balanced = ((on / onCount) + (off / offCount)) / 2;
                return (float)(balanced * balanced * 100);
            }
        }

        private static Substrate Grid(int n) => new Substrate(SubstrateLayer.Grid(n, n), SubstrateLayer.Grid(n, n));

        private static (ShiftEvaluator Evaluator, int Generations) Evolve(int shift, int seed, int limit)
        {
            using var random = new SeededRandom(seed);
            var generator = new InnovationGenerator();
            Substrate substrate = Grid(5);
            float[][] patterns = Patterns(5, 30, 1);
            var evaluator = new ShiftEvaluator(substrate.CreateCppn(generator), generator, substrate, 5, shift, patterns);

            for (int i = 1; i <= limit; i++)
            {
                evaluator.Evaluate();
                if (Accuracy(substrate.ToCompactNetwork(evaluator.FittestGenome), 5, shift, patterns) >= 1) return (evaluator, i);
            }

            return (evaluator, limit);
        }

        /// <summary>
        /// Every output cell must copy the input cell at its position: 650 possible connections, of which the 25 from
        /// each cell to itself (and the biases) matter. On five seeds HyperNEAT needed 7 to 22 generations; direct NEAT
        /// on the 650 connections was at 89% of the training cells and 78% of unseen ones after 200 generations
        /// </summary>
        [Fact]
        public void Evolution_LearnsToCopyAPattern()
        {
            var (evaluator, generations) = Evolve(0, 1, 100);

            Assert.True(generations < 60, $"{generations} generations");
            ICompactNetwork network = Grid(5).ToCompactNetwork(evaluator.FittestGenome);

            // a rule of the geometry rather than 650 separate weights: it copies patterns it was not trained on
            Assert.Equal(1f, Accuracy(network, 5, 0, Patterns(5, 100, 2)));
        }

        /// <summary>
        /// On five seeds HyperNEAT moved the patterns one cell to the right after 54 to 113 generations
        /// </summary>
        [Fact]
        public void Evolution_LearnsToMoveAPattern()
        {
            var (evaluator, generations) = Evolve(1, 4, 200);

            Assert.True(generations < 200, "not solved");
            Assert.Equal(1f, Accuracy(Grid(5).ToCompactNetwork(evaluator.FittestGenome), 5, 1, Patterns(5, 100, 2)));
        }

        [Fact]
        public void Evolution_GoesTheSameOnAnyNumberOfThreads()
        {
            static float[] Run(int threads)
            {
                using var random = new SeededRandom(3);
                var generator = new InnovationGenerator();
                Substrate substrate = Grid(3);
                var evaluator = new ShiftEvaluator(substrate.CreateCppn(generator), generator, substrate, 3, 0, Patterns(3, 10, 1))
                {
                    MaxDegreeOfParallelism = threads
                };

                for (int i = 0; i < 5; i++) evaluator.Evaluate();
                evaluator.EvaluateGenomes();
                return evaluator.Genomes.Select(x => x.Fitness).ToArray();
            }

            Assert.Equal(Run(1), Run(-1));
        }

        [Fact]
        public void Evaluator_ChecksItsCppnAndSubstrate()
        {
            var generator = new InnovationGenerator();
            Substrate substrate = Grid(3);
            float[][] patterns = Patterns(3, 5, 1);

            Assert.Throws<ArgumentException>(() => new ShiftEvaluator(Genome.CreateMinimal(4, 3, generator), generator, substrate, 3, 0, patterns));
            Assert.Throws<ArgumentNullException>(() => new ShiftEvaluator(substrate.CreateCppn(generator), generator, null, 3, 0, patterns));

            var evaluator = new ShiftEvaluator(substrate.CreateCppn(generator), generator, substrate, 3, 0, patterns);
            Assert.Equal(150, evaluator.PopulationSize);
            Assert.Equal(0.5f, evaluator.Settings.WeightPerturbation);

            // a finer grid of the same space takes the same CPPNs
            evaluator.Substrate = Grid(4);
            Assert.Throws<ArgumentException>(() => evaluator.Substrate = new Substrate(SubstrateLayer.Line(3), SubstrateLayer.Line(3)));
            Assert.Throws<ArgumentNullException>(() => evaluator.Substrate = null);
            var invalid = Grid(3);
            invalid.MaxWeight = -1;
            Assert.Throws<ArgumentOutOfRangeException>(() => evaluator.Substrate = invalid);
        }
    }
}
